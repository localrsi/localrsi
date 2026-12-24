//! `RunStore` on `state.db`.

use async_trait::async_trait;
use localrsi_types::{
    cluster::RolloutBatch,
    error::{BudgetResource, ErrorReport, StoreError},
    id::{AgentId, BatchId, ContentHash, HypothesisId, RunId, StepId},
    inference::TokenUsage,
    num::{FiniteF64, MicroUsd},
    schema,
    specialize::TrainingCheckpoint,
    store::*,
    swarm::*,
    time::UnixMillis,
    verify::{
        Certification, CertificationSummary, Claim, FrozenFinalists, Registration, TestResult,
        VaultCertificate, VaultVerdict,
    },
};
use serde::{Deserialize, Serialize};
use sqlx::sqlite::SqliteRow;

use super::{
    access::{
        Packed, Write, bytes, conflict, db, get, hash, int, key, missing, receipt_hash, tag,
        unsigned, untag,
    },
    observe,
    recipes::Recipe,
    sqlite::{Databases, Value, backend},
};

/// What `hypotheses.candidate_json` adds to the other columns.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct CandidateBody {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) finding: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) parents: Vec<HypothesisId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) discovery: Option<TestResult>,
}

fn command(config: &RunConfig) -> (&'static str, Option<BudgetSpec>) {
    match config {
        RunConfig::Discover { config } => ("discover", Some(config.budget)),
        RunConfig::Specialize { config } => ("specialize", Some(config.budget)),
        RunConfig::Train { .. } => ("train", None),
    }
}

fn record(row: &SqliteRow) -> Result<RunRecord, StoreError> {
    let config: RunConfig = serde_json::from_str(get(row, "config_json")?)?;
    Ok(RunRecord {
        run: NewRun {
            run_id: RunId(key(row, "run_id")?),
            config,
            config_hash: hash(row, "config_hash")?,
            code_version: get(row, "code_version")?,
        },
        phase: untag(get(row, "phase")?)?,
        status: untag(get(row, "status")?)?,
        dataset_fingerprint: bytes(row, "dataset_fingerprint")?.map(ContentHash),
        split_hash: bytes(row, "split_hash")?.map(ContentHash),
        freeze_hash: bytes(row, "freeze_hash")?.map(ContentHash),
        m_run: unsigned(row, "m_run")?,
        spend: SpendSummary {
            settled: MicroUsd(unsigned(row, "spend_settled")?),
            reserved: MicroUsd(unsigned(row, "spend_reserved")?),
            tokens: unsigned(row, "tokens_settled")?,
        },
        last_seq: unsigned(row, "last_seq")?,
    })
}

const RUN: &str = "SELECT runs.*, freezes.freeze_hash FROM runs LEFT JOIN freezes USING (run_id) WHERE run_id = ?1";

impl Databases {
    async fn rows(&self, sql: &'static str, key: &[u8]) -> Result<Vec<SqliteRow>, StoreError> {
        sqlx::query(sql)
            .bind(key)
            .fetch_all(&self.readers)
            .await
            .map_err(db)
    }

    async fn row(&self, sql: &'static str, key: &[u8]) -> Result<Option<SqliteRow>, StoreError> {
        sqlx::query(sql)
            .bind(key)
            .fetch_optional(&self.readers)
            .await
            .map_err(db)
    }
}

pub(crate) fn step_outcome(row: &SqliteRow) -> Result<Option<StepOutcome>, StoreError> {
    let usage = TokenUsage {
        prompt_tokens: unsigned(row, "prompt_tokens")? as u32,
        cached_prompt_tokens: unsigned(row, "cached_tokens")? as u32,
        completion_tokens: unsigned(row, "completion_tokens")? as u32,
    };
    let spend = MicroUsd(unsigned(row, "spend")?);
    Ok(match get::<&str>(row, "state")? {
        "ok" => Some(StepOutcome::Ok {
            output_hash: hash(row, "output_hash")?,
            usage,
            spend,
        }),
        "error" => {
            let error: ErrorReport = serde_json::from_str(get(row, "error_json")?)?;
            Some(StepOutcome::Err {
                error,
                usage,
                spend,
            })
        }
        _ => None,
    })
}

pub(crate) async fn put_receipt(
    write: &mut Write<'_>,
    run: RunId,
    receipt: &StoredReceipt,
) -> Result<(), StoreError> {
    let sql = "INSERT INTO verification_receipts (receipt_hash, run_id, kind, subject, schema_version, body_json, created_ms) \
               VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7) ON CONFLICT (receipt_hash) DO NOTHING";
    sqlx::query(sql)
        .bind(receipt.receipt_hash.0.as_slice())
        .bind(run.0.as_slice())
        .bind(tag(&receipt.kind)?)
        .bind(receipt.subject.map(|subject| subject.0.to_vec()))
        .bind(i64::from(receipt.schema_version))
        .bind(receipt.body_json.as_str())
        .bind(write.now)
        .execute(&mut *write.tx)
        .await
        .map(drop)
        .map_err(db)
}

/// Returns whether it was new.
pub(crate) async fn register(
    write: &mut Write<'_>,
    hypothesis: HypothesisId,
    claim_hash: ContentHash,
    claim: &Claim,
) -> Result<bool, StoreError> {
    let body = serde_json::to_string(claim)?;
    let values = [
        ("hypothesis", Value::Blob(&hypothesis.0)),
        ("claim_hash", Value::Blob(&claim_hash.0)),
        ("claim", Value::Text(&body)),
        ("claim_version", Value::Int(1)),
    ];
    let new = write
        .run(Recipe::RegisterHypothesis, &values)
        .await?
        .is_some();
    if new {
        count(write).await?;
        let event = SwarmEventKind::HypothesisRegistered {
            hypothesis_id: hypothesis,
            m: write.m_run,
        };
        write.event(&event).await?;
    }
    Ok(new)
}

/// MT-04. Implicit rows make no event each, because there can be hundreds of thousands.
pub(crate) async fn register_implicit(
    write: &mut Write<'_>,
    hypothesis: HypothesisId,
) -> Result<(), StoreError> {
    let values = [("hypothesis", Value::Blob(&hypothesis.0))];
    if write
        .run(Recipe::RegisterImplicit, &values)
        .await?
        .is_some()
    {
        count(write).await?;
    }
    Ok(())
}

async fn count(write: &mut Write<'_>) -> Result<(), StoreError> {
    let row = write.run(Recipe::CountHypothesis, &[]).await?;
    write.m_run = unsigned(&row.ok_or_else(|| missing("run"))?, "m_run")?;
    Ok(())
}

async fn put_agent(
    write: &mut Write<'_>,
    run: RunId,
    agent: &AgentSnapshot,
) -> Result<(), StoreError> {
    let sql = "INSERT INTO agents (agent_id, run_id, role, island, phase, next_step, tool_calls, tokens_used, target) \
               VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9) \
               ON CONFLICT (agent_id) DO UPDATE SET island = excluded.island, phase = excluded.phase, \
                   next_step = excluded.next_step, tool_calls = excluded.tool_calls, \
                   tokens_used = excluded.tokens_used, target = excluded.target";
    sqlx::query(sql)
        .bind(agent.agent_id.0.as_slice())
        .bind(run.0.as_slice())
        .bind(tag(&agent.role)?)
        .bind(i64::from(agent.island))
        .bind(tag(&agent.phase)?)
        .bind(i64::from(agent.next_step))
        .bind(i64::from(agent.tool_calls))
        .bind(int(agent.tokens_used)?)
        .bind(agent.target.map(|target| target.0.to_vec()))
        .execute(&mut *write.tx)
        .await
        .map_err(db)?;
    let stored: Vec<Vec<u8>> = sqlx::query_scalar(
        "SELECT blob_hash FROM agent_messages WHERE agent_id = ?1 ORDER BY position",
    )
    .bind(agent.agent_id.0.as_slice())
    .fetch_all(&mut *write.tx)
    .await
    .map_err(db)?;
    let same = stored
        .iter()
        .zip(&agent.transcript)
        .all(|(old, new)| *old == new.0);
    if !same || stored.len() > agent.transcript.len() {
        return Err(conflict(
            "a stored transcript",
            "a transcript that is not its continuation",
        ));
    }
    for (position, message) in agent.transcript.iter().enumerate().skip(stored.len()) {
        put_message(write, agent.agent_id, position as u32, *message).await?;
    }
    Ok(())
}

pub(crate) async fn put_message(
    write: &mut Write<'_>,
    agent: AgentId,
    position: u32,
    message: ContentHash,
) -> Result<(), StoreError> {
    sqlx::query("INSERT INTO agent_messages (agent_id, position, blob_hash) VALUES (?1, ?2, ?3)")
        .bind(agent.0.as_slice())
        .bind(i64::from(position))
        .bind(message.0.as_slice())
        .execute(&mut *write.tx)
        .await
        .map(drop)
        .map_err(db)
}

/// Which limit a refused reservation hit.
pub(crate) async fn exhausted(
    write: &mut Write<'_>,
    run: RunId,
    spend: u64,
) -> Result<StoreError, StoreError> {
    let sql = "SELECT max_spend_microusd IS NOT NULL AND spend_settled + spend_reserved + ?2 > max_spend_microusd \
               FROM runs WHERE run_id = ?1";
    let query = sqlx::query_scalar::<_, bool>(sql)
        .bind(run.0.as_slice())
        .bind(int(spend)?);
    let by_spend = query.fetch_one(&mut *write.tx).await.map_err(db)?;
    let resource = if by_spend {
        BudgetResource::Spend
    } else {
        BudgetResource::Tokens
    };
    Ok(StoreError::BudgetExhausted { resource })
}

fn hypothesis(row: &SqliteRow, run_id: RunId) -> Result<HypothesisCandidate, StoreError> {
    let hypothesis_id = HypothesisId(key(row, "hypothesis_id")?);
    let body: Option<&str> = get(row, "candidate_json")?;
    let body: CandidateBody = body
        .map(serde_json::from_str)
        .transpose()?
        .unwrap_or_default();
    Ok(HypothesisCandidate {
        schema_version: schema::HYPOTHESIS,
        hypothesis_id,
        finding: body.finding,
        run_id,
        author: AgentId(key(row, "author")?),
        island: get::<Option<i64>>(row, "island")?.unwrap_or(0) as u32,
        parents: body.parents,
        registration: Registration {
            hypothesis_id,
            claim_hash: hash(row, "claim_hash")?,
        },
        claim: serde_json::from_str(get(row, "claim_json")?)?,
        discovery: body.discovery,
        status: untag(get(row, "status")?)?,
    })
}

pub(crate) fn cell_values<'a>(key: &'a CellKey) -> [(&'static str, Value<'a>); 6] {
    [
        ("island", Value::Int(i64::from(key.island))),
        ("entity", Value::Text(&key.entity)),
        ("family", Value::Text(&key.measure_family)),
        ("method", Value::Text(&key.method)),
        ("band", Value::Int(i64::from(key.effect_band))),
        ("complexity", Value::Int(i64::from(key.complexity_band))),
    ]
}

#[async_trait]
impl RunStore for Databases {
    async fn create_run(&self, run: &NewRun) -> Result<RunRecord, StoreError> {
        let (command, budget) = command(&run.config);
        let limit = |value: Option<u64>| value.map(int).transpose();
        let max_spend = limit(
            budget
                .and_then(|budget| budget.max_spend)
                .map(|spend| spend.0),
        )?;
        let max_tokens = limit(budget.and_then(|budget| budget.max_tokens))?;
        let now = self.now().0;
        let (mut tx, _writer) = self.begin(true).await?;
        let sql = "INSERT INTO runs (run_id, command, config_json, config_hash, code_version, phase, status, \
                                     max_spend_microusd, max_tokens, created_ms, updated_ms) \
                   VALUES (?1, ?2, ?3, ?4, ?5, 'connect', 'running', ?6, ?7, ?8, ?8) ON CONFLICT (run_id) DO NOTHING";
        sqlx::query(sql)
            .bind(run.run_id.0.as_slice())
            .bind(command)
            .bind(serde_json::to_string(&run.config)?)
            .bind(run.config_hash.0.as_slice())
            .bind(run.code_version.as_str())
            .bind(max_spend)
            .bind(max_tokens)
            .bind(now)
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        let row = sqlx::query(RUN)
            .bind(run.run_id.0.as_slice())
            .fetch_one(&mut *tx)
            .await
            .map_err(db)?;
        tx.commit().await.map_err(db)?;
        record(&row)
    }

    async fn run(&self, run_id: RunId) -> Result<RunRecord, StoreError> {
        let row = self.row(RUN, &run_id.0).await?;
        record(&row.ok_or_else(|| missing(format!("run {run_id}")))?)
    }

    async fn acquire_lease(
        &self,
        run_id: RunId,
        owner: &str,
        ttl_ms: u64,
    ) -> Result<Lease, StoreError> {
        let now = self.now().0;
        let expires_at = now.saturating_add(int(ttl_ms)?);
        let (mut tx, _writer) = self.begin(true).await?;
        let known: bool =
            sqlx::query_scalar("SELECT EXISTS (SELECT 1 FROM runs WHERE run_id = ?1)")
                .bind(run_id.0.as_slice())
                .fetch_one(&mut *tx)
                .await
                .map_err(db)?;
        if !known {
            return Err(missing(format!("run {run_id}")));
        }
        let values = [
            ("run", Value::Blob(&run_id.0)),
            ("owner", Value::Text(owner)),
            ("expires", Value::Int(expires_at)),
            ("now", Value::Int(now)),
        ];
        let row = super::sqlite::execute(&mut tx, Recipe::AcquireLease, &values)
            .await
            .map_err(db)?;
        let row = row.ok_or(StoreError::LeaseHeld { run: run_id })?;
        let epoch = unsigned(&row, "lease_epoch")?;
        tx.commit().await.map_err(db)?;
        Ok(Lease {
            run_id,
            owner: owner.to_owned(),
            epoch,
            expires_at: UnixMillis(expires_at),
        })
    }

    async fn renew_lease(&self, lease: &Lease, ttl_ms: u64) -> Result<Lease, StoreError> {
        let mut write = self.write(lease, false).await?;
        let expires_at = write.now.saturating_add(int(ttl_ms)?);
        sqlx::query("UPDATE runs SET lease_expires_ms = ?2 WHERE run_id = ?1")
            .bind(lease.run_id.0.as_slice())
            .bind(expires_at)
            .execute(&mut *write.tx)
            .await
            .map_err(db)?;
        write.commit().await?;
        Ok(Lease {
            expires_at: UnixMillis(expires_at),
            ..lease.clone()
        })
    }

    async fn release_lease(&self, lease: Lease) -> Result<(), StoreError> {
        let mut write = self.write(&lease, false).await?;
        sqlx::query("UPDATE runs SET lease_expires_ms = 0, lease_owner = NULL WHERE run_id = ?1")
            .bind(lease.run_id.0.as_slice())
            .execute(&mut *write.tx)
            .await
            .map_err(db)?;
        write.commit().await
    }

    async fn advance_phase(
        &self,
        lease: &Lease,
        from: RunPhase,
        to: RunPhase,
    ) -> Result<(), StoreError> {
        let (old, new) = (tag(&from)?, tag(&to)?);
        if to as u8 != from as u8 + 1 {
            return Err(conflict(&old, &new));
        }
        let mut write = self.write(lease, true).await?;
        let values = [("from", Value::Text(&old)), ("to", Value::Text(&new))];
        if write.run(Recipe::AdvancePhase, &values).await?.is_none() {
            return Err(conflict(&old, &new));
        }
        write
            .event(&SwarmEventKind::PhaseEntered { phase: to })
            .await?;
        write.commit().await
    }

    async fn set_status(&self, lease: &Lease, status: RunStatus) -> Result<(), StoreError> {
        let mut write = self.write(lease, true).await?;
        set_status(&mut write, lease.run_id, status).await?;
        write.commit().await
    }

    async fn seal(
        &self,
        lease: &Lease,
        dataset_fingerprint: ContentHash,
        split_hash: ContentHash,
    ) -> Result<(), StoreError> {
        let mut write = self.write(lease, true).await?;
        // A run is sealed once. The same values again are a resume.
        let sql = "UPDATE runs SET dataset_fingerprint = ?2, split_hash = ?3 WHERE run_id = ?1 \
                   AND (dataset_fingerprint IS NULL OR dataset_fingerprint = ?2) \
                   AND (split_hash IS NULL OR split_hash = ?3)";
        let done = sqlx::query(sql)
            .bind(lease.run_id.0.as_slice())
            .bind(dataset_fingerprint.0.as_slice())
            .bind(split_hash.0.as_slice())
            .execute(&mut *write.tx)
            .await
            .map_err(db)?;
        if done.rows_affected() == 0 {
            return Err(conflict("sealed", "sealed with another dataset or split"));
        }
        write.commit().await
    }

    async fn agents(&self, run_id: RunId) -> Result<Vec<AgentSnapshot>, StoreError> {
        let agents = self
            .rows(
                "SELECT * FROM agents WHERE run_id = ?1 ORDER BY agent_id",
                &run_id.0,
            )
            .await?;
        let sql = "SELECT m.agent_id, m.blob_hash FROM agent_messages AS m JOIN agents USING (agent_id) \
                   WHERE run_id = ?1 ORDER BY m.agent_id, m.position";
        let messages = self.rows(sql, &run_id.0).await?;
        let mut messages = messages.iter().peekable();
        let mut found = Vec::with_capacity(agents.len());
        for row in &agents {
            let agent_id = AgentId(key(row, "agent_id")?);
            let mut transcript = Vec::new();
            while let Some(message) = messages.peek()
                && key(message, "agent_id")? == agent_id.0
            {
                transcript.push(hash(message, "blob_hash")?);
                messages.next();
            }
            found.push(AgentSnapshot {
                agent_id,
                role: untag(get(row, "role")?)?,
                island: unsigned(row, "island")? as u32,
                phase: untag(get(row, "phase")?)?,
                next_step: unsigned(row, "next_step")? as u32,
                tool_calls: unsigned(row, "tool_calls")? as u32,
                tokens_used: unsigned(row, "tokens_used")?,
                target: bytes(row, "target")?.map(HypothesisId),
                transcript,
            });
        }
        Ok(found)
    }

    async fn put_agents(&self, lease: &Lease, agents: &[AgentSnapshot]) -> Result<(), StoreError> {
        let mut write = self.write(lease, false).await?;
        for agent in agents {
            put_agent(&mut write, lease.run_id, agent).await?;
        }
        write.commit().await
    }

    async fn begin_step(
        &self,
        lease: &Lease,
        intent: &StepIntent,
    ) -> Result<StepStart, StoreError> {
        let limits = match self.run(lease.run_id).await?.run.config {
            RunConfig::Discover { config } => config.agent,
            _ => AgentLimits::default(),
        };
        let mut write = self.write(lease, intent.reserve_spend.0 > 0).await?;
        put_agent(&mut write, lease.run_id, &intent.agent).await?;
        let step = [("step", Value::Blob(&intent.step_id.0))];
        let amounts = [
            ("step", Value::Blob(&intent.step_id.0)),
            ("spend", Value::Int(int(intent.reserve_spend.0)?)),
            ("tokens", Value::Int(int(intent.reserve_tokens)?)),
            (
                "max_attempts",
                Value::Int(i64::from(limits.max_step_attempts)),
            ),
        ];
        let known = sqlx::query("SELECT * FROM steps WHERE step_id = ?1")
            .bind(intent.step_id.0.as_slice())
            .fetch_optional(&mut *write.tx)
            .await
            .map_err(db)?;
        let start = match known {
            Some(row) => match step_outcome(&row)? {
                Some(outcome) => StepStart::Replay(outcome),
                None if get::<&str>(&row, "state")? == "quarantined" => StepStart::Quarantined,
                None => {
                    // The process died during the step.
                    lose_attempts(
                        &mut write,
                        intent.step_id,
                        unsigned(&row, "reserved_spend")?,
                    )
                    .await?;
                    write.run(Recipe::ChargeAbandoned, &step).await?;
                    if unsigned(&row, "attempt")? >= u64::from(limits.max_step_attempts) {
                        write.run(Recipe::QuarantineStep, &amounts).await?;
                        let agent = AgentSnapshot {
                            phase: AgentPhase::Quarantined,
                            ..intent.agent.clone()
                        };
                        put_agent(&mut write, lease.run_id, &agent).await?;
                        StepStart::Quarantined
                    } else {
                        if write.run(Recipe::Reserve, &amounts).await?.is_none() {
                            return Err(exhausted(
                                &mut write,
                                lease.run_id,
                                intent.reserve_spend.0,
                            )
                            .await?);
                        }
                        let row = write.run(Recipe::RetryStep, &amounts).await?;
                        let row = row.ok_or_else(|| missing("step"))?;
                        StepStart::Execute {
                            attempt: unsigned(&row, "attempt")? as u32,
                        }
                    }
                }
            },
            None => {
                if write.run(Recipe::Reserve, &amounts).await?.is_none() {
                    return Err(exhausted(&mut write, lease.run_id, intent.reserve_spend.0).await?);
                }
                let kind = tag(&intent.kind)?;
                let values = [
                    amounts[0],
                    amounts[1],
                    amounts[2],
                    ("agent", Value::Blob(&intent.agent.agent_id.0)),
                    ("step_index", Value::Int(i64::from(intent.agent.next_step))),
                    ("kind", Value::Text(&kind)),
                    ("input_hash", Value::Blob(&intent.input_hash.0)),
                    ("visible_epoch", Value::Null),
                    ("base_weights_hash", Value::Null),
                    ("adapter_hash", Value::Null),
                    ("adapter_version", Value::Int(0)),
                ];
                write.run(Recipe::OpenStep, &values).await?;
                StepStart::Execute { attempt: 1 }
            }
        };
        write.commit().await?;
        Ok(start)
    }

    async fn commit_step(&self, lease: &Lease, commit: StepCommit) -> Result<(), StoreError> {
        let StepCommit {
            step_id,
            outcome,
            agent,
            blobs,
            events,
        } = commit;
        let packed = tokio::task::spawn_blocking(move || {
            let pack = |blob: Blob| {
                let packed = Packed::of(blob.bytes);
                (packed.hash == blob.hash).then_some(packed)
            };
            blobs.into_iter().map(pack).collect::<Option<Vec<_>>>()
        });
        let packed = packed.await.map_err(backend)?;
        let packed = packed.ok_or_else(|| backend("a blob does not match its hash"))?;

        let mut write = self.write(lease, false).await?;
        let known = sqlx::query("SELECT * FROM steps WHERE step_id = ?1")
            .bind(step_id.0.as_slice())
            .fetch_optional(&mut *write.tx)
            .await
            .map_err(db)?;
        let known = known.ok_or_else(|| missing(format!("step {step_id}")))?;
        if let Some(stored) = step_outcome(&known)? {
            return if stored == outcome {
                Ok(())
            } else {
                Err(StoreError::ReplayMismatch { step: step_id })
            };
        }
        for blob in &packed {
            blob.insert(&mut write.tx).await?;
        }
        let kind = untag(get(&known, "kind")?)?;
        finish_step(&mut write, step_id, &outcome, None, false).await?;
        put_agent(&mut write, lease.run_id, &agent).await?;
        let (usage, error) = match outcome {
            StepOutcome::Ok { usage, .. } => (usage, None),
            StepOutcome::Err { error, usage, .. } => (usage, Some(error)),
        };
        write
            .event(&SwarmEventKind::StepCompleted {
                step_id,
                step_kind: kind,
                usage,
                error,
            })
            .await?;
        for event in &events {
            write.event(event).await?;
        }
        write.commit().await
    }

    async fn register_hypothesis(
        &self,
        lease: &Lease,
        hypothesis: HypothesisId,
        claim: &Claim,
        implicit: &[HypothesisId],
    ) -> Result<Registration, StoreError> {
        let claim_hash = ContentHash::of_json("localrsi.claim.v1", claim)?;
        let mut write = self.write(lease, false).await?;
        register(&mut write, hypothesis, claim_hash, claim).await?;
        for other in implicit {
            register_implicit(&mut write, *other).await?;
        }
        let stored = sqlx::query("SELECT claim_hash FROM hypotheses WHERE hypothesis_id = ?1")
            .bind(hypothesis.0.as_slice())
            .fetch_one(&mut *write.tx)
            .await
            .map_err(db)?;
        let claim_hash = bytes(&stored, "claim_hash")?.map(ContentHash);
        let claim_hash = claim_hash.ok_or_else(|| conflict("implicit", "registered"))?;
        write.commit().await?;
        Ok(Registration {
            hypothesis_id: hypothesis,
            claim_hash,
        })
    }

    async fn put_hypothesis(
        &self,
        lease: &Lease,
        hypothesis: &HypothesisCandidate,
    ) -> Result<(), StoreError> {
        let mut write = self.write(lease, false).await?;
        let body = CandidateBody {
            finding: hypothesis.finding.clone(),
            parents: hypothesis.parents.clone(),
            discovery: hypothesis.discovery.clone(),
        };
        let discovery = hypothesis.discovery.as_ref();
        let sql = "UPDATE hypotheses SET status = ?2, island = ?3, author = ?4, p_log10 = ?5, effect = ?6, \
                   candidate_json = ?7 WHERE hypothesis_id = ?1 AND status <> 'implicit' RETURNING hypothesis_id";
        let row = sqlx::query(sql)
            .bind(hypothesis.hypothesis_id.0.as_slice())
            .bind(tag(&hypothesis.status)?)
            .bind(i64::from(hypothesis.island))
            .bind(hypothesis.author.0.as_slice())
            .bind(discovery.map(|result| result.p.log10_p()))
            .bind(
                discovery
                    .and_then(|result| result.effect)
                    .map(|effect| effect.value.get()),
            )
            .bind(serde_json::to_string(&body)?)
            .fetch_optional(&mut *write.tx)
            .await
            .map_err(db)?;
        row.ok_or_else(|| missing(format!("hypothesis {}", hypothesis.hypothesis_id)))?;
        let event = SwarmEventKind::HypothesisStatusChanged {
            hypothesis_id: hypothesis.hypothesis_id,
            status: hypothesis.status,
        };
        write.event(&event).await?;
        write.commit().await
    }

    /// Implicit rows have no claim and are left out, and so are claims of the open epoch, which
    /// have no author yet.
    async fn hypotheses(
        &self,
        run_id: RunId,
        status: Option<HypothesisStatus>,
    ) -> Result<Vec<HypothesisCandidate>, StoreError> {
        let sql = "SELECT * FROM hypotheses WHERE run_id = ?1 AND author IS NOT NULL AND status <> 'implicit' \
                   AND (?2 IS NULL OR status = ?2) ORDER BY hypothesis_id";
        let rows = sqlx::query(sql)
            .bind(run_id.0.as_slice())
            .bind(status.map(|status| tag(&status)).transpose()?)
            .fetch_all(&self.readers)
            .await
            .map_err(db)?;
        rows.iter().map(|row| hypothesis(row, run_id)).collect()
    }

    async fn offer_elite(&self, lease: &Lease, cell: &ArchiveCell) -> Result<bool, StoreError> {
        let mut write = self.write(lease, false).await?;
        let sql = "SELECT elite FROM archive_cells WHERE run_id = ?1 AND island = ?2 AND entity = ?3 \
                   AND measure_family = ?4 AND method = ?5 AND effect_band = ?6 AND complexity_band = ?7";
        let before = sqlx::query(sql)
            .bind(lease.run_id.0.as_slice())
            .bind(i64::from(cell.key.island))
            .bind(cell.key.entity.as_str())
            .bind(cell.key.measure_family.as_str())
            .bind(cell.key.method.as_str())
            .bind(i64::from(cell.key.effect_band))
            .bind(i64::from(cell.key.complexity_band))
            .fetch_optional(&mut *write.tx)
            .await
            .map_err(db)?;
        let before = before.map(|row| key::<16>(&row, "elite")).transpose()?;
        let after = offer(&mut write, &cell.key, cell.elite, cell.score.get()).await?;
        let changed = before != Some(after);
        if changed {
            let event = SwarmEventKind::CellImproved {
                key: cell.key.clone(),
                elite: cell.elite,
                score: cell.score,
            };
            write.event(&event).await?;
        }
        write.commit().await?;
        Ok(changed)
    }

    async fn archive(&self, run_id: RunId) -> Result<Vec<ArchiveCell>, StoreError> {
        let sql = "SELECT * FROM archive_cells WHERE run_id = ?1 ORDER BY island, entity, measure_family, method, \
                   effect_band, complexity_band";
        let rows = self.rows(sql, &run_id.0).await?;
        let cell = |row: &SqliteRow| {
            Ok(ArchiveCell {
                schema_version: unsigned(row, "schema_version")? as u32,
                run_id,
                key: CellKey {
                    island: unsigned(row, "island")? as u32,
                    entity: get(row, "entity")?,
                    measure_family: get(row, "measure_family")?,
                    method: get(row, "method")?,
                    effect_band: unsigned(row, "effect_band")? as u8,
                    complexity_band: unsigned(row, "complexity_band")? as u8,
                },
                elite: HypothesisId(key(row, "elite")?),
                score: FiniteF64::new(get(row, "score")?).map_err(backend)?,
                visits: unsigned(row, "visits")?,
            })
        };
        rows.iter().map(cell).collect()
    }

    async fn put_receipt(&self, lease: &Lease, receipt: &StoredReceipt) -> Result<(), StoreError> {
        let mut write = self.write(lease, false).await?;
        put_receipt(&mut write, lease.run_id, receipt).await?;
        write.commit().await
    }

    async fn receipt(&self, wanted: ContentHash) -> Result<StoredReceipt, StoreError> {
        let row = self
            .row(
                "SELECT * FROM verification_receipts WHERE receipt_hash = ?1",
                &wanted.0,
            )
            .await?;
        let row = row.ok_or_else(|| missing(format!("receipt {wanted}")))?;
        Ok(StoredReceipt {
            receipt_hash: wanted,
            kind: untag(get(&row, "kind")?)?,
            subject: bytes(&row, "subject")?.map(HypothesisId),
            schema_version: unsigned(&row, "schema_version")? as u32,
            body_json: get(&row, "body_json")?,
        })
    }

    async fn blob(&self, wanted: ContentHash) -> Result<Vec<u8>, StoreError> {
        Packed::read(&self.readers, wanted).await?.unpack()
    }

    async fn freeze(
        &self,
        lease: &Lease,
        frozen: &FrozenFinalists,
    ) -> Result<ContentHash, StoreError> {
        let freeze_hash = crate::gate::freeze_hash(frozen)?;
        let mut write = self.write(lease, true).await?;
        let known = sqlx::query("SELECT freeze_hash FROM freezes WHERE run_id = ?1")
            .bind(lease.run_id.0.as_slice())
            .fetch_optional(&mut *write.tx)
            .await
            .map_err(db)?;
        if let Some(known) = known {
            let same = hash(&known, "freeze_hash")? == freeze_hash;
            return if same {
                Ok(freeze_hash)
            } else {
                Err(conflict("frozen", "frozen with other finalists"))
            };
        }
        if frozen.run_id != lease.run_id {
            return Err(conflict("the run of the lease", "a freeze of another run"));
        }
        let sql = "INSERT INTO freezes (run_id, freeze_hash, m_run, finalists, body_json, created_ms) \
                   VALUES (?1, ?2, ?3, ?4, ?5, ?6)";
        sqlx::query(sql)
            .bind(lease.run_id.0.as_slice())
            .bind(freeze_hash.0.as_slice())
            .bind(int(frozen.m_run)?)
            .bind(frozen.finalists.len() as i64)
            .bind(serde_json::to_string(frozen)?)
            .bind(write.now)
            .execute(&mut *write.tx)
            .await
            .map_err(db)?;
        for finalist in &frozen.finalists {
            let sql = "UPDATE hypotheses SET status = 'finalist', \
                       candidate_json = json_set(COALESCE(candidate_json, '{}'), '$.finding', ?2) \
                       WHERE hypothesis_id = ?1 AND status = 'survived' RETURNING hypothesis_id";
            let row = sqlx::query(sql)
                .bind(finalist.registration.hypothesis_id.0.as_slice())
                .bind(finalist.finding.as_str())
                .fetch_optional(&mut *write.tx)
                .await
                .map_err(db)?;
            row.ok_or_else(|| conflict("a hypothesis that did not survive", "finalist"))?;
        }
        let finalists = frozen.finalists.len() as u64;
        write
            .event(&SwarmEventKind::FinalistsFrozen {
                freeze_hash,
                finalists,
                m_run: frozen.m_run,
            })
            .await?;
        write.commit().await?;
        Ok(freeze_hash)
    }

    async fn frozen(&self, run_id: RunId) -> Result<Option<FrozenFinalists>, StoreError> {
        let row = self
            .row(
                "SELECT freeze_hash, body_json FROM freezes WHERE run_id = ?1",
                &run_id.0,
            )
            .await?;
        let Some(row) = row else { return Ok(None) };
        let frozen: FrozenFinalists = serde_json::from_str(get(&row, "body_json")?)?;
        schema::check(
            "frozen_finalists",
            frozen.schema_version,
            schema::FROZEN_FINALISTS,
        )?;
        if crate::gate::freeze_hash(&frozen)? != hash(&row, "freeze_hash")? {
            return Err(backend("the stored freeze does not match its hash"));
        }
        Ok(Some(frozen))
    }

    async fn put_certification(
        &self,
        lease: &Lease,
        certification: &Certification,
    ) -> Result<(), StoreError> {
        let summary = &certification.summary;
        let body_json = serde_json::to_string(summary)?;
        let receipt = StoredReceipt {
            receipt_hash: receipt_hash(summary)?,
            kind: ReceiptKind::Certification,
            subject: None,
            schema_version: summary.schema_version,
            body_json,
        };
        let mut write = self.write(lease, true).await?;
        let known = sqlx::query("SELECT receipt_hash FROM verification_receipts WHERE run_id = ?1 AND kind = 'certification'")
            .bind(lease.run_id.0.as_slice())
            .fetch_optional(&mut *write.tx)
            .await
            .map_err(db)?;
        if let Some(known) = known {
            let same = hash(&known, "receipt_hash")? == receipt.receipt_hash;
            return if same {
                Ok(())
            } else {
                Err(conflict("certified", "certified with another result"))
            };
        }
        put_receipt(&mut write, lease.run_id, &receipt).await?;
        for certificate in &certification.certificates {
            put_certificate(&mut write, lease.run_id, certificate).await?;
        }
        write.commit().await
    }

    async fn certificates(&self, run_id: RunId) -> Result<Vec<VaultCertificate>, StoreError> {
        // Finalists are sorted by their IDs, and so are their certificates.
        let sql =
            "SELECT body_json FROM vault_certificates WHERE run_id = ?1 ORDER BY hypothesis_id";
        let rows = self.rows(sql, &run_id.0).await?;
        rows.iter()
            .map(|row| Ok(serde_json::from_str(get(row, "body_json")?)?))
            .collect()
    }

    async fn put_checkpoint(
        &self,
        lease: &Lease,
        checkpoint: &TrainingCheckpoint,
    ) -> Result<(), StoreError> {
        let mut write = self.write(lease, true).await?;
        let sql = "INSERT INTO training_checkpoints (run_id, job_id, step, adapter_hash, schema_version, body_json, created_ms) \
                   VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7) \
                   ON CONFLICT (run_id, job_id, step) DO UPDATE SET adapter_hash = excluded.adapter_hash, \
                       schema_version = excluded.schema_version, body_json = excluded.body_json";
        sqlx::query(sql)
            .bind(lease.run_id.0.as_slice())
            .bind(checkpoint.job_id.0.as_slice())
            .bind(int(checkpoint.step)?)
            .bind(checkpoint.adapter.adapter_hash.0.as_slice())
            .bind(i64::from(checkpoint.schema_version))
            .bind(serde_json::to_string(checkpoint)?)
            .bind(write.now)
            .execute(&mut *write.tx)
            .await
            .map_err(db)?;
        write.commit().await
    }

    async fn latest_checkpoint(
        &self,
        run_id: RunId,
    ) -> Result<Option<TrainingCheckpoint>, StoreError> {
        let sql = "SELECT body_json FROM training_checkpoints WHERE run_id = ?1 ORDER BY created_ms DESC, step DESC LIMIT 1";
        let row = self.row(sql, &run_id.0).await?;
        row.map(|row| Ok(serde_json::from_str(get(&row, "body_json")?)?))
            .transpose()
    }

    async fn put_batch(&self, lease: &Lease, batch: &RolloutBatch) -> Result<bool, StoreError> {
        let bytes = serde_json::to_vec(batch)?;
        let packed = tokio::task::spawn_blocking(move || Packed::of(bytes))
            .await
            .map_err(backend)?;
        let mut write = self.write(lease, false).await?;
        packed.insert(&mut write.tx).await?;
        let sql = "INSERT INTO rollout_batches (batch_id, run_id, node_id, adapter_version, rollouts, state, blob_hash, received_ms) \
                   VALUES (?1, ?2, ?3, ?4, ?5, 'accepted', ?6, ?7) ON CONFLICT (batch_id) DO NOTHING";
        let done = sqlx::query(sql)
            .bind(batch.batch_id.0.as_slice())
            .bind(lease.run_id.0.as_slice())
            .bind(batch.node_id.0.as_slice())
            .bind(int(batch.adapter_version)?)
            .bind(batch.rollouts.len() as i64)
            .bind(packed.hash.0.as_slice())
            .bind(write.now)
            .execute(&mut *write.tx)
            .await
            .map_err(db)?;
        write.commit().await?;
        Ok(done.rows_affected() == 1)
    }

    async fn ready_batches(
        &self,
        lease: &Lease,
        oldest_accepted: u64,
        limit: u32,
    ) -> Result<Vec<RolloutBatch>, StoreError> {
        let mut write = self.write(lease, false).await?;
        write
            .run(
                Recipe::StaleBatches,
                &[("oldest_accepted", Value::Int(int(oldest_accepted)?))],
            )
            .await?;
        let sql = "SELECT blob_hash FROM rollout_batches WHERE run_id = ?1 AND state = 'accepted' \
                   ORDER BY adapter_version, received_ms, batch_id LIMIT ?2";
        let rows = sqlx::query(sql)
            .bind(lease.run_id.0.as_slice())
            .bind(i64::from(limit))
            .fetch_all(&mut *write.tx)
            .await
            .map_err(db)?;
        write.commit().await?;
        let mut batches = Vec::with_capacity(rows.len());
        for row in rows {
            let packed = Packed::read(&self.readers, hash(&row, "blob_hash")?).await?;
            let read = tokio::task::spawn_blocking(move || packed.unpack())
                .await
                .map_err(backend)??;
            batches.push(serde_json::from_slice(&read)?);
        }
        Ok(batches)
    }

    async fn consume_batches(
        &self,
        lease: &Lease,
        batches: &[BatchId],
        optimizer_step: u64,
    ) -> Result<(), StoreError> {
        let mut write = self.write(lease, false).await?;
        for batch in batches {
            let values = [
                ("batch", Value::Blob(&batch.0)),
                ("optimizer_step", Value::Int(int(optimizer_step)?)),
            ];
            let used = write.run(Recipe::ConsumeBatch, &values).await?;
            used.ok_or_else(|| conflict("a batch that is used or stale", "consumed"))?;
        }
        write.commit().await
    }

    async fn events(
        &self,
        run_id: RunId,
        after: u64,
        limit: u32,
    ) -> Result<Vec<SwarmEvent>, StoreError> {
        let sql = "SELECT seq, at_ms, body_json FROM run_events WHERE run_id = ?1 AND seq > ?2 ORDER BY seq LIMIT ?3";
        let rows = sqlx::query(sql)
            .bind(run_id.0.as_slice())
            .bind(int(after)?)
            .bind(i64::from(limit))
            .fetch_all(&self.readers)
            .await
            .map_err(db)?;
        let event = |row: &SqliteRow| {
            Ok(SwarmEvent {
                schema_version: schema::SWARM_EVENT,
                run_id,
                seq: unsigned(row, "seq")?,
                at: UnixMillis(get(row, "at_ms")?),
                kind: serde_json::from_str(get(row, "body_json")?)?,
            })
        };
        rows.iter().map(event).collect()
    }

    async fn findings(
        &self,
        run_id: RunId,
        changed_after: Option<u64>,
        limit: u32,
    ) -> Result<Vec<FindingRow>, StoreError> {
        observe::findings(self, run_id, changed_after, limit).await
    }

    async fn finding_counts(
        &self,
        run_id: RunId,
    ) -> Result<Vec<(HypothesisStatus, u64)>, StoreError> {
        observe::finding_counts(self, run_id).await
    }

    async fn closed_epoch(&self, run_id: RunId) -> Result<u32, StoreError> {
        observe::closed_epoch(self, run_id).await
    }
}

pub(crate) async fn set_status(
    write: &mut Write<'_>,
    run: RunId,
    status: RunStatus,
) -> Result<(), StoreError> {
    let done = sqlx::query("UPDATE runs SET status = ?2 WHERE run_id = ?1 AND status <> ?2")
        .bind(run.0.as_slice())
        .bind(tag(&status)?)
        .execute(&mut *write.tx)
        .await
        .map_err(db)?;
    if done.rows_affected() == 1 {
        write
            .event(&SwarmEventKind::StatusChanged {
                status,
                budget: None,
            })
            .await?;
    }
    Ok(())
}

/// Returns the elite of the cell after the offer.
pub(crate) async fn offer(
    write: &mut Write<'_>,
    cell: &CellKey,
    elite: HypothesisId,
    score: f64,
) -> Result<[u8; 16], StoreError> {
    let mut values = cell_values(cell).to_vec();
    values.extend([
        ("elite", Value::Blob(&elite.0)),
        ("score", Value::Real(score)),
    ]);
    let row = write.run(Recipe::OfferElite, &values).await?;
    key(&row.ok_or_else(|| missing("archive cell"))?, "elite")
}

/// The process died during `step`. What its tries can have cost beyond `reserved` counts as spent,
/// like the reservation itself (`11f`, H-4).
async fn lose_attempts(
    write: &mut Write<'_>,
    step: StepId,
    reserved: u64,
) -> Result<(), StoreError> {
    let sql = "SELECT COALESCE(SUM(COALESCE(billed_micro_usd, reserved_micro_usd)), 0) AS most \
               FROM step_attempts WHERE step_id = ?1";
    let row = sqlx::query(sql)
        .bind(step.0.as_slice())
        .fetch_one(&mut *write.tx)
        .await
        .map_err(db)?;
    let lost = unsigned(&row, "most")?.saturating_sub(reserved);
    if lost > 0 {
        let values = [("lost", Value::Int(int(lost)?))];
        write.run(Recipe::LoseAttempts, &values).await?;
    }
    forget_attempts(write, step).await
}

/// The cost of the turn of `step` is in the same transaction.
pub(crate) async fn forget_attempts(write: &mut Write<'_>, step: StepId) -> Result<(), StoreError> {
    let values = [("step", Value::Blob(&step.0))];
    write.run(Recipe::ForgetAttempts, &values).await.map(drop)
}

/// Settles the reservation and closes the step. `charged` is what the budget pays when that
/// differs from the usage of the last try.
pub(crate) async fn finish_step(
    write: &mut Write<'_>,
    step: StepId,
    outcome: &StepOutcome,
    charged: Option<(u64, u64)>,
    deadline: bool,
) -> Result<(), StoreError> {
    let (output, error, usage, spend) = match outcome {
        StepOutcome::Ok {
            output_hash,
            usage,
            spend,
        } => (Some(output_hash), None, usage, spend),
        StepOutcome::Err {
            error,
            usage,
            spend,
        } => (None, Some(serde_json::to_string(error)?), usage, spend),
    };
    let of_usage = u64::from(usage.prompt_tokens) + u64::from(usage.completion_tokens);
    let (spend, tokens) = charged.unwrap_or((spend.0, of_usage));
    let values = [
        ("step", Value::Blob(&step.0)),
        ("actual_spend", Value::Int(int(spend)?)),
        ("actual_tokens", Value::Int(int(tokens)?)),
        (
            "output_hash",
            output.map_or(Value::Null, |output| Value::Blob(&output.0)),
        ),
        ("error", error.as_deref().map_or(Value::Null, Value::Text)),
        ("prompt_tokens", Value::Int(i64::from(usage.prompt_tokens))),
        (
            "cached_tokens",
            Value::Int(i64::from(usage.cached_prompt_tokens)),
        ),
        (
            "completion_tokens",
            Value::Int(i64::from(usage.completion_tokens)),
        ),
        ("tool_deadline", Value::Int(i64::from(deadline))),
    ];
    write.run(Recipe::SettleRun, &values).await?;
    let close = if output.is_some() {
        Recipe::FinishStep
    } else {
        Recipe::FailStep
    };
    let closed = write.run(close, &values).await?;
    closed
        .map(drop)
        .ok_or(StoreError::ReplayMismatch { step })?;
    forget_attempts(write, step).await
}

async fn put_certificate(
    write: &mut Write<'_>,
    run: RunId,
    certificate: &VaultCertificate,
) -> Result<(), StoreError> {
    let sql = "INSERT INTO vault_certificates (run_id, hypothesis_id, freeze_hash, certificate_hash, schema_version, look, \
                                               vault_rank, denominator, p_used_log10, p_adjusted_log10, verdict, body_json) \
               VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)";
    sqlx::query(sql)
        .bind(run.0.as_slice())
        .bind(certificate.hypothesis_id.0.as_slice())
        .bind(certificate.freeze_hash.0.as_slice())
        .bind(receipt_hash(certificate)?.0.as_slice())
        .bind(i64::from(certificate.schema_version))
        .bind(i64::from(certificate.look))
        .bind(int(certificate.rank)?)
        .bind(int(certificate.denominator)?)
        .bind(certificate.p_used.log10_p())
        .bind(certificate.p_adjusted.log10_p())
        .bind(tag(&certificate.verdict)?)
        .bind(serde_json::to_string(certificate)?)
        .execute(&mut *write.tx)
        .await
        .map_err(db)?;
    let status = match certificate.verdict {
        VaultVerdict::Certified => "certified",
        _ => "vault_rejected",
    };
    sqlx::query("UPDATE hypotheses SET status = ?2 WHERE hypothesis_id = ?1")
        .bind(certificate.hypothesis_id.0.as_slice())
        .bind(status)
        .execute(&mut *write.tx)
        .await
        .map_err(db)?;
    let event = SwarmEventKind::Certified {
        hypothesis_id: certificate.hypothesis_id,
        verdict: certificate.verdict,
    };
    write.event(&event).await
}

/// The summary that [`RunStore::put_certification`] stored.
pub(crate) async fn certification(
    store: &Databases,
    run: RunId,
) -> Result<Option<Certification>, StoreError> {
    let sql =
        "SELECT body_json FROM verification_receipts WHERE run_id = ?1 AND kind = 'certification'";
    let Some(row) = store.row(sql, &run.0).await? else {
        return Ok(None);
    };
    let summary: CertificationSummary = serde_json::from_str(get(&row, "body_json")?)?;
    schema::check(
        "certification_summary",
        summary.schema_version,
        schema::CERTIFICATION_SUMMARY,
    )?;
    Ok(Some(Certification {
        summary,
        certificates: store.certificates(run).await?,
    }))
}
