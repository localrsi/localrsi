//! What the coordinator needs from its store beyond the frozen `RunStore` (spec `08`, 12.3).
//!
//! One batch is one transaction: the log rows, the tables of `03`, the texts that arrived with
//! the events, and the events for observers.

use std::sync::LazyLock;

use async_trait::async_trait;
use localrsi_types::{
    control::CommandActor,
    error::{ErrorReport, SqlRejection, StoreError},
    id::{AgentId, ContentHash, HypothesisId, RunId, StepId},
    inference::TokenUsage,
    num::{FiniteF64, MicroUsd},
    redact::Redacted,
    schema,
    store::{Lease, StepOutcome, StoredReceipt},
    swarm::{CellKey, HypothesisStatus, SwarmEvent, SwarmEventKind as Event},
    time::UnixMillis,
    verify::{Certification, CheckId, Claim, FalsificationReport, TestResult},
};
use sqlx::sqlite::SqliteRow;

use super::{
    access::{Need, Packed, Write, conflict, db, get, hash, int, key, missing, tag, unsigned},
    export, ledger, private,
    recipes::{Recipe, Script},
    sqlite::{Databases, Value, backend},
    state::{
        self, cell_values, finish_step, forget_attempts, put_message, put_receipts, register,
        register_implicit,
    },
};
use crate::{
    Inherited, PopulationRule,
    core::{
        event::{AgentRow, ControlEvent, EpochSummary, Method, Record, Stamped, StepEnd, StepRow},
        note::Note,
        state::{Answered, RunHeader, payload_digest},
    },
    runtime::kernel::{Batch, Logged},
    search::{archive::key_parts, blackboard::Card, island::SearchSpace},
};

/// CP-14.
const LARGE_WAL: u64 = 64 << 20;
const LOG: &str = "localrsi.control.v1";
pub(crate) const LOG_START: ContentHash = ContentHash([0; 32]);

/// Texts and documents that arrive with one event. The event itself has only their hashes.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Side {
    pub(crate) blobs: Vec<Packed>,
    /// Of `TurnResult::Claim`.
    pub(crate) claim: Option<Claim>,
    /// Of `ToolResult::Tested`.
    pub(crate) result: Option<(HypothesisId, TestResult)>,
    pub(crate) receipts: Vec<StoredReceipt>,
}

impl Side {
    pub(crate) fn bytes(&self) -> usize {
        let blobs: usize = self.blobs.iter().map(Packed::stored_bytes).sum();
        let receipts: usize = self
            .receipts
            .iter()
            .map(|receipt| receipt.body_json.len())
            .sum();
        let claim = self
            .claim
            .as_ref()
            .map_or(0, |claim| 600 + claim.measurement.sql.get().len());
        blobs + receipts + claim + if self.result.is_some() { 400 } else { 0 }
    }
}

/// Counts that the tables give, for the comparison with a replayed state (section 8.1, step 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Tally {
    pub(crate) m_run: u64,
    pub(crate) rows: u64,
    pub(crate) claims: u64,
    pub(crate) agents: u64,
    pub(crate) lsn: u64,
}

/// A candidate that did not become a finalist, as the report shows it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Other {
    pub(crate) hypothesis: HypothesisId,
    pub(crate) entity: String,
    pub(crate) measure: String,
    pub(crate) method: String,
    pub(crate) p_log10: Option<f64>,
    pub(crate) effect: Option<f64>,
    /// `refuted`, `candidate` (nobody could decide) or `survived` (behind the screen).
    pub(crate) status: HypothesisStatus,
    pub(crate) check: Option<CheckId>,
}

/// Run-level counts of the report.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Totals {
    pub(crate) scouts: u64,
    pub(crate) skeptics: u64,
    pub(crate) quarantined: u64,
    pub(crate) turns: u64,
    pub(crate) epochs: u64,
    /// Claims with a supported result on Discovery.
    pub(crate) candidates: u64,
    /// Accepted operator commands that steer (CP-163).
    pub(crate) steered: u64,
    /// Turns that asked for nothing valid, by the code that the agent was given.
    pub(crate) refused: Vec<(Option<SqlRejection>, u64)>,
}

/// Numbers that reports cite, and those that have a receipt (NFR-021).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Grounding {
    pub cited: u64,
    pub grounded: u64,
}

#[async_trait]
pub(crate) trait ControlStore: Send + Sync {
    /// See [`crate::Stores::inherit_lineages`].
    async fn inherit_lineages(
        &self,
        lineage: ContentHash,
        former: &[ContentHash],
    ) -> Result<(), StoreError>;

    /// See [`crate::Stores::inherit_populations`].
    async fn inherit_populations(
        &self,
        lineage: ContentHash,
        sketches: &[Vec<u8>],
        rule: PopulationRule,
    ) -> Result<Inherited, StoreError>;

    /// Writes one batch in one transaction, after the fence. Returns what observers may see.
    async fn commit(
        &self,
        lease: &Lease,
        header: &RunHeader,
        batch: &Batch,
    ) -> Result<Vec<SwarmEvent>, StoreError>;

    /// Rows after `lsn`, whose chain ends in `chain`. Returns the new end of the chain.
    async fn control_log(
        &self,
        run: RunId,
        lsn: u64,
        chain: ContentHash,
        limit: u32,
    ) -> Result<(Vec<Stamped>, ContentHash), StoreError>;

    /// `(epoch, closed_lsn, state_hash, search_hash)`, ascending.
    async fn epochs(
        &self,
        run: RunId,
    ) -> Result<Vec<(u32, u64, ContentHash, ContentHash)>, StoreError>;

    async fn tally(&self, run: RunId) -> Result<Tally, StoreError>;

    /// Writes down that a try of `step` may cost `most`, and returns its ID, which no other try of
    /// the run ever gets. It survives power loss once this returns.
    async fn reserve_attempt(
        &self,
        lease: &Lease,
        step: StepId,
        most: MicroUsd,
    ) -> Result<u64, StoreError>;

    /// What that try did cost, and no other. Does nothing once the end of its turn is on disk.
    async fn settle_attempt(
        &self,
        lease: &Lease,
        attempt: u64,
        cost: MicroUsd,
    ) -> Result<(), StoreError>;

    /// What the tries of each turn can have cost whose end is not on disk, in micro-dollars.
    async fn attempts(&self, run: RunId) -> Result<Vec<(StepId, u64)>, StoreError>;

    /// How many worker processes a program has killed in this run (FR-032).
    async fn crashes(&self, run: RunId, code: ContentHash) -> Result<u32, StoreError>;

    /// Adds one, which survives power loss once this returns the new number.
    async fn count_crash(&self, lease: &Lease, code: ContentHash) -> Result<u32, StoreError>;

    /// The hashes of an agent's messages, in order.
    async fn transcript(&self, agent: AgentId) -> Result<Vec<ContentHash>, StoreError>;

    async fn packed(&self, blob: ContentHash) -> Result<Packed, StoreError>;

    async fn claim(&self, hypothesis: HypothesisId) -> Result<Claim, StoreError>;

    /// The Discovery result and the standard battery of a tested claim.
    async fn evidence(
        &self,
        hypothesis: HypothesisId,
    ) -> Result<(TestResult, ContentHash, FalsificationReport), StoreError>;

    /// Every hypothesis of the run, implicit ones included, sorted.
    async fn hypothesis_ids(&self, run: RunId) -> Result<Vec<HypothesisId>, StoreError>;

    /// What `put_certification` stored.
    async fn certification(&self, run: RunId) -> Result<Option<Certification>, StoreError>;

    /// Every candidate that is not a finalist, best first, with what ended it.
    async fn others(&self, run: RunId) -> Result<Vec<Other>, StoreError>;

    async fn totals(&self, run: RunId) -> Result<Totals, StoreError>;

    /// Sums of the grounding receipts of a run.
    async fn grounding(&self, run: RunId) -> Result<Grounding, StoreError>;

    /// Something that happened after the last batch. Survives the process like a batch does.
    /// The answer to a command is stored with it, as in a batch.
    async fn note(&self, lease: &Lease, event: &Event) -> Result<(), StoreError>;

    /// The answer to a command of this run, however old it is (CP-161).
    async fn answered(
        &self,
        run: RunId,
        actor: CommandActor,
        id: u64,
    ) -> Result<Option<Answered>, StoreError>;

    /// Writes `transcripts.jsonl` (section 2.6).
    async fn export(&self, run: RunId) -> Result<(), StoreError>;

    /// What [`Self::finish`] or a report before a crash stored.
    async fn run_receipt(&self, run: RunId) -> Result<Option<StoredReceipt>, StoreError>;

    /// The receipt, and status `Completed`.
    async fn finish(&self, lease: &Lease, receipt: &StoredReceipt) -> Result<(), StoreError>;

    /// CP-14: after each epoch close.
    async fn checkpoint(&self) -> Result<(), StoreError>;

    /// Writes a file of the run's directory as a whole or not at all.
    async fn save(&self, name: &str, body: Vec<u8>) -> Result<(), StoreError>;

    /// Gives page cache back (section 7.3).
    async fn shrink(&self) -> Result<(), StoreError>;
}

/// An event, and the answer in it if it is one to a command.
async fn put_command(write: &mut Write<'_>, event: &Event) -> Result<(), StoreError> {
    if let Event::OperatorCommand {
        command_id,
        actor,
        command,
        ack,
    } = event
    {
        let sql = "INSERT INTO control_commands (run_id, actor, command_id, payload_digest, ack_json) \
                   VALUES (?1, ?2, ?3, ?4, ?5)";
        sqlx::query(sql)
            .bind(write.run.0.as_slice())
            .bind(tag(actor)?)
            .bind(command_id.cast_signed())
            .bind(payload_digest(command).0.as_slice())
            .bind(serde_json::to_string(ack)?)
            .execute(write.connection().await?)
            .await
            .map_err(db)?;
    }
    write.event(event)
}

/// An archive key with the names it stands for.
pub(crate) fn named_cell(space: &SearchSpace, packed: u64) -> CellKey {
    let parts = key_parts(packed);
    CellKey {
        island: u32::from(parts.island),
        entity: space.name(parts.entity).to_owned(),
        measure_family: space.name(parts.measure).to_owned(),
        method: Method::from_index(parts.method)
            .map_or("unknown", Method::tag)
            .to_owned(),
        effect_band: parts.band.min(9),
        complexity_band: parts.complexity.min(3),
    }
}

fn link(before: ContentHash, lsn: u64, at: i64, kind: &str, body: &str) -> ContentHash {
    ContentHash::of_parts(
        LOG,
        &[
            &before.0,
            &lsn.to_le_bytes(),
            &at.to_le_bytes(),
            kind.as_bytes(),
            body.as_bytes(),
        ],
    )
}

struct Commit<'a, 'b> {
    write: Write<'a>,
    run: RunId,
    header: &'b RunHeader,
}

impl Commit<'_, '_> {
    fn log(&mut self, entry: &Logged) -> Result<(), StoreError> {
        let event = &entry.event;
        let ends = &mut self.write.ends;
        if event.lsn != ends.lsn + 1 {
            return Err(conflict(
                "the end of the log",
                "an event of another position",
            ));
        }
        let body = serde_json::to_string(&event.event)?;
        let kind = event.event.kind();
        (ends.lsn, ends.chain) = (
            event.lsn,
            link(ends.chain, event.lsn, event.at.0, kind, &body),
        );
        let chain = ends.chain;
        let values = [
            ("lsn", Value::Int(int(event.lsn)?)),
            ("at", Value::Int(event.at.0)),
            ("epoch", Value::Int(i64::from(entry.epoch))),
            ("kind", Value::Text(kind)),
            ("body", Value::Text(&body)),
            ("chain", Value::Blob(&chain.0)),
        ];
        let append = Recipe::AppendControl.script();
        self.write.later(append, &values, Need::Nothing)
    }

    /// What `entry` changes, apart from the log.
    async fn apply(&mut self, entry: &Logged) -> Result<(), StoreError> {
        let event = &entry.event;
        // A stale event changes nothing, so what came with it is of no use.
        let first = event.lsn == 1;
        let side = entry
            .side
            .as_deref()
            .filter(|_| first || !entry.records.is_empty());
        if let Some(side) = side {
            for blob in &side.blobs {
                blob.insert(&mut self.write)?;
            }
            put_receipts(&mut self.write, &side.receipts)?;
        }
        for record in &entry.records {
            self.record(record, side, entry.epoch).await?;
        }
        let taken = entry
            .records
            .iter()
            .any(|record| matches!(record, Record::ApplyTurn { .. }));
        if let Some((hypothesis, result)) =
            side.and_then(|side| side.result.as_ref()).filter(|_| taken)
        {
            self.result(*hypothesis, result)?;
        }
        Ok(())
    }

    async fn record(
        &mut self,
        record: &Record,
        side: Option<&Side>,
        epoch: u32,
    ) -> Result<(), StoreError> {
        let write = &mut self.write;
        match record {
            Record::Agent(row) => self.agent(row),
            Record::Note {
                agent,
                position,
                hash,
                note,
            } => {
                let blob = note_blob(note)?;
                if blob.hash != *hash {
                    return Err(backend("a note does not match its hash"));
                }
                blob.insert(write)?;
                put_message(write, *agent, *position, *hash)
            }
            Record::Message {
                agent,
                position,
                hash,
            } => put_message(write, *agent, *position, *hash),
            Record::OpenStep(row) => self.open_step(row),
            Record::ChargeStep { step, lost, tokens } => {
                let id = [("step", Value::Blob(&step.0))];
                write.run(Recipe::ChargeAbandoned, &id).await?;
                if (*lost, *tokens) != (0, 0) {
                    let values = [
                        ("lost", Value::Int(int(*lost)?)),
                        ("lost_tokens", Value::Int(int(*tokens)?)),
                    ];
                    write.run(Recipe::LoseAttempts, &values).await?;
                }
                forget_attempts(write, *step)?;
                // The reservation is spent. Whatever ends the step later must not return it.
                sqlx::query(
                    "UPDATE steps SET reserved_spend = 0, reserved_tokens = 0 WHERE step_id = ?1",
                )
                .bind(step.0.as_slice())
                .execute(write.connection().await?)
                .await
                .map(drop)
                .map_err(db)
            }
            Record::TurnFailed { step } => forget_attempts(write, *step),
            Record::RetryStep {
                step,
                spend,
                tokens,
                attempt,
            } => {
                self.reserve(*spend, *tokens)?;
                let values = [
                    ("step", Value::Blob(&step.0)),
                    ("spend", Value::Int(int(*spend)?)),
                    ("tokens", Value::Int(int(*tokens)?)),
                    ("max_attempts", Value::Int(self.attempts())),
                ];
                let row = self.write.run(Recipe::RetryStep, &values).await?;
                let row = row.ok_or_else(|| conflict("a step that is not running", "retried"))?;
                let same = unsigned(&row, "attempt")? == u64::from(*attempt) + 1;
                if same {
                    Ok(())
                } else {
                    Err(conflict("another attempt", "retried"))
                }
            }
            Record::EndStep(end) => self.end_step(end),
            Record::QuarantineStep { step } => {
                let values = [
                    ("step", Value::Blob(&step.0)),
                    ("max_attempts", Value::Int(self.attempts())),
                ];
                let row = self.write.run(Recipe::QuarantineStep, &values).await?;
                row.map(drop)
                    .ok_or_else(|| conflict("a step that is not running", "quarantined"))
            }
            Record::ApplyTurn { step, epoch } => {
                let values = [
                    ("step", Value::Blob(&step.0)),
                    ("epoch", Value::Int(i64::from(*epoch))),
                ];
                let need = Need::State("a turn that is open or applied", "applied");
                write.later(Recipe::ApplyTurn.script(), &values, need)
            }
            Record::Register {
                hypothesis,
                claim_hash,
            } => {
                let claim = side.and_then(|side| side.claim.as_ref());
                let claim = claim.ok_or_else(|| missing("the claim of a registration"))?;
                register(write, *hypothesis, *claim_hash, claim)
                    .await
                    .map(drop)
            }
            Record::Implicit { sealed, count } => {
                let run = self.run;
                let groups = (0..*count).map(|ordinal| implicit_id(run, *sealed, ordinal));
                register_implicit(write, &groups.collect::<Vec<_>>()).await
            }
            Record::Status {
                hypothesis,
                status,
                island,
                author,
                parent,
            } => {
                static STATUS: LazyLock<Script> = LazyLock::new(|| {
                    Script::new(
                        "UPDATE hypotheses SET status = :status, island = :island, author = :author, \
                             candidate_json = CASE WHEN :parent IS NULL THEN candidate_json \
                                 ELSE json_set(COALESCE(candidate_json, '{}'), '$.parents', json_array(:parent)) END \
                         WHERE hypothesis_id = :hypothesis;",
                    )
                });
                let (tag, parent) = (tag(status)?, parent.map(|parent| parent.to_string()));
                let author = author.as_ref();
                let values = [
                    ("hypothesis", Value::Blob(&hypothesis.0)),
                    ("status", Value::Text(&tag)),
                    ("island", Value::Int(i64::from(*island))),
                    (
                        "author",
                        author.map_or(Value::Null, |author| Value::Blob(&author.0)),
                    ),
                    ("parent", parent.as_deref().map_or(Value::Null, Value::Text)),
                ];
                let need = Need::Entity("a hypothesis whose status changed");
                write.later(&STATUS, &values, need)?;
                write.event(&Event::HypothesisStatusChanged {
                    hypothesis_id: *hypothesis,
                    status: *status,
                })
            }
            Record::Elite { key, elite, score } => {
                let cell = named_cell(&self.header.space, *key);
                let score = f64::from(*score);
                state::offer(write, &cell, *elite, score).await?;
                let score = FiniteF64::new(score).map_err(backend)?;
                write.event(&Event::CellImproved {
                    key: cell,
                    elite: *elite,
                    score,
                })
            }
            Record::Vacate { key, elite } => {
                let cell = named_cell(&self.header.space, *key);
                let mut values = cell_values(&cell).to_vec();
                values.push(("elite", Value::Blob(&elite.0)));
                write.run(Recipe::VacateCell, &values).await?;
                write.event(&Event::CellVacated {
                    key: cell,
                    elite: *elite,
                })
            }
            Record::Refuted { hypothesis, check } => write.event(&Event::Refuted {
                hypothesis_id: *hypothesis,
                check: *check,
            }),
            Record::Card { card } => self.card(card).await,
            Record::CardEvicted { card, epoch } => sqlx::query(
                "UPDATE blackboard_cards SET evicted_epoch = ?3 WHERE run_id = ?1 AND card_id = ?2",
            )
            .bind(self.run.0.as_slice())
            .bind(card.as_slice())
            .bind(i64::from(*epoch))
            .execute(write.connection().await?)
            .await
            .map(drop)
            .map_err(db),
            Record::Migrated { from, to, elites } => {
                let event = Event::Migrated {
                    from: u32::from(*from),
                    to: u32::from(*to),
                    elites: elites.clone(),
                };
                write.event(&event)
            }
            Record::Stopped { agent, reason } => write.event(&Event::AgentStopped {
                agent_id: *agent,
                reason: *reason,
            }),
            Record::Epoch(summary) => self.close_epoch(summary),
            Record::Phase { from, to } => {
                let (old, new) = (tag(from)?, tag(to)?);
                let values = [("from", Value::Text(&old)), ("to", Value::Text(&new))];
                let row = write.run(Recipe::AdvancePhase, &values).await?;
                row.ok_or_else(|| conflict(&old, &new))?;
                self.write.event(&Event::PhaseEntered { phase: *to })
            }
            Record::Run { status } => state::set_status(write, self.run, *status).await,
            Record::Breaker {
                route,
                breaker,
                lanes,
            } => {
                let event = Event::BackendChanged {
                    route: u32::from(*route),
                    breaker: *breaker,
                    lanes: *lanes,
                };
                write.event(&event)
            }
            Record::Command {
                id,
                actor,
                command,
                ack,
            } => {
                // CP-160. `epoch` is a column of the log row in the same transaction.
                tracing::info!(id, ?command, ?ack, epoch, "operator command");
                let command = (**command).clone();
                put_command(
                    write,
                    &Event::OperatorCommand {
                        command_id: *id,
                        actor: *actor,
                        command,
                        ack: *ack,
                    },
                )
                .await
            }
        }
    }

    fn attempts(&self) -> i64 {
        i64::from(self.header.limits.max_step_attempts.clamp(1, 255))
    }

    /// CP-128: the reducer asked its copy of the totals before. The database decides. Without a
    /// reservation the transaction ends, and with it the step.
    fn reserve(&mut self, spend: u64, tokens: u64) -> Result<(), StoreError> {
        // The step of a tool reserves nothing, so no budget can refuse it.
        if (spend, tokens) == (0, 0) {
            return Ok(());
        }
        let values = [
            ("spend", Value::Int(int(spend)?)),
            ("tokens", Value::Int(int(tokens)?)),
        ];
        let reserve = Recipe::Reserve.script();
        self.write.later(reserve, &values, Need::Budget(spend))
    }

    fn agent(&mut self, row: &AgentRow) -> Result<(), StoreError> {
        let role = if row.target.is_some() {
            localrsi_types::swarm::AgentRole::Skeptic
        } else {
            localrsi_types::swarm::AgentRole::Scout
        };
        let (role_tag, phase, archetype) = (tag(&role)?, tag(&row.phase)?, tag(&row.archetype)?);
        let stop = row.stop.map(|stop| tag(&stop)).transpose()?;
        let target = row.target.as_ref();
        let values = [
            ("agent", Value::Blob(&row.agent.0)),
            ("role", Value::Text(&role_tag)),
            ("island", Value::Int(i64::from(row.island))),
            ("phase", Value::Text(&phase)),
            ("next_step", Value::Int(i64::from(row.next_step))),
            ("tool_calls", Value::Int(i64::from(row.tool_calls))),
            ("tokens", Value::Int(int(row.tokens)?)),
            (
                "target",
                target.map_or(Value::Null, |target| Value::Blob(&target.0)),
            ),
            ("archetype", Value::Text(&archetype)),
            ("rung", Value::Int(i64::from(row.rung))),
            ("stop", stop.as_deref().map_or(Value::Null, Value::Text)),
        ];
        // Whoever is at a later step has a row since the first one.
        let (put, need) = if row.next_step > 0 {
            (Recipe::MoveAgent, Need::Entity("agent"))
        } else {
            (Recipe::PutAgent, Need::Nothing)
        };
        self.write.later(put.script(), &values, need)?;
        if !row.phase.is_terminal() {
            return Ok(());
        }
        // Observers follow live agents in the snapshots.
        let event = Event::AgentAdvanced {
            agent_id: row.agent,
            role,
            island: u32::from(row.island),
            phase: row.phase,
            step: u32::from(row.next_step),
        };
        self.write.event(&event)
    }

    fn open_step(&mut self, row: &StepRow) -> Result<(), StoreError> {
        self.reserve(row.spend, row.tokens)?;
        let weights = self
            .header
            .routes
            .get(usize::from(row.route))
            .and_then(|route| route.base_weights);
        // The tag of the policy belongs to steps that called a model.
        let weights = weights.filter(|_| row.visible_epoch.is_some());
        let blob = |hash: Option<&'_ ContentHash>| hash.map(|hash| hash.0);
        let (weights, adapter) = (blob(weights.as_ref()), blob(row.adapter.as_ref()));
        let kind = tag(&row.kind)?;
        let values = [
            ("step", Value::Blob(&row.step.0)),
            ("agent", Value::Blob(&row.agent.0)),
            ("step_index", Value::Int(i64::from(row.index))),
            ("kind", Value::Text(&kind)),
            ("input_hash", Value::Blob(&row.input.0)),
            ("spend", Value::Int(int(row.spend)?)),
            ("tokens", Value::Int(int(row.tokens)?)),
            (
                "visible_epoch",
                row.visible_epoch
                    .map_or(Value::Null, |epoch| Value::Int(i64::from(epoch))),
            ),
            (
                "base_weights_hash",
                weights
                    .as_ref()
                    .map_or(Value::Null, |hash| Value::Blob(hash)),
            ),
            (
                "adapter_hash",
                adapter
                    .as_ref()
                    .map_or(Value::Null, |hash| Value::Blob(hash)),
            ),
            ("adapter_version", Value::Int(int(row.adapter_version)?)),
        ];
        let open = Recipe::OpenStep.script();
        self.write.later(open, &values, Need::Nothing)
    }

    fn end_step(&mut self, end: &StepEnd) -> Result<(), StoreError> {
        let usage = TokenUsage {
            prompt_tokens: end.usage.prompt,
            cached_prompt_tokens: end.usage.cached,
            completion_tokens: end.usage.completion,
        };
        let spend = MicroUsd(end.spend);
        let error = end.error.map(|(class, code)| ErrorReport {
            schema_version: schema::ERROR_REPORT,
            class,
            code: code.to_owned(),
            message: Redacted::literal(code),
        });
        let outcome = match (end.output, &error) {
            (Some(output_hash), _) => StepOutcome::Ok {
                output_hash,
                usage,
                spend,
            },
            (None, Some(error)) => StepOutcome::Err {
                error: error.clone(),
                usage,
                spend,
            },
            (None, None) => return Err(backend("a step ended without output and error")),
        };
        let charged = Some((end.spend, end.tokens));
        finish_step(&mut self.write, end.step, &outcome, charged, end.deadline)?;
        self.write.event(&Event::StepCompleted {
            step_id: end.step,
            step_kind: end.kind,
            usage,
            error,
        })
    }

    fn result(&mut self, hypothesis: HypothesisId, result: &TestResult) -> Result<(), StoreError> {
        static PUT: LazyLock<Script> = LazyLock::new(|| {
            Script::new(
                "UPDATE hypotheses SET p_log10 = :p, effect = :effect, \
                     candidate_json = json_set(COALESCE(candidate_json, '{}'), '$.discovery', json(:result)) \
                 WHERE hypothesis_id = :hypothesis;",
            )
        });
        let effect = result.effect.map(|effect| effect.value.get());
        let body = serde_json::to_string(result)?;
        let values = [
            ("hypothesis", Value::Blob(&hypothesis.0)),
            ("p", Value::Real(result.p.log10_p())),
            ("effect", effect.map_or(Value::Null, Value::Real)),
            ("result", Value::Text(&body)),
        ];
        self.write.later(&PUT, &values, Need::Nothing)
    }

    async fn card(&mut self, card: &Card) -> Result<(), StoreError> {
        let mut receipt = card.receipt.0.to_vec();
        if let crate::search::blackboard::CardFact::Verified { hypothesis, .. } = card.fact {
            // The reducer knows the claim. Its receipt is the one of its battery.
            let sql = "SELECT receipt_hash FROM verification_receipts WHERE subject = ?1 AND kind = 'falsification' \
                       ORDER BY created_ms, receipt_hash LIMIT 1";
            let query = sqlx::query_scalar(sql).bind(hypothesis.0.as_slice());
            receipt = query
                .fetch_optional(self.write.connection().await?)
                .await
                .map_err(db)?
                .ok_or_else(|| missing("a receipt"))?;
        }
        let sql = "INSERT INTO blackboard_cards (run_id, card_id, partition, kind, body_json, receipt_hash, island, \
                                                 support, created_epoch, confirmed_epoch) \
                   VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10) \
                   ON CONFLICT (run_id, card_id) DO UPDATE SET support = excluded.support, \
                       confirmed_epoch = excluded.confirmed_epoch, evicted_epoch = NULL";
        sqlx::query(sql)
            .bind(self.run.0.as_slice())
            .bind(card.id.as_slice())
            .bind(tag(&card.partition)?)
            .bind(card.fact.kind())
            .bind(serde_json::to_string(&card.fact)?)
            .bind(receipt)
            .bind(i64::from(card.island))
            .bind(i64::from(card.support().max(1)))
            .bind(i64::from(card.created))
            .bind(i64::from(card.confirmed))
            .execute(self.write.connection().await?)
            .await
            .map(drop)
            .map_err(db)
    }

    fn close_epoch(&mut self, summary: &EpochSummary) -> Result<(), StoreError> {
        let values = [
            ("epoch", Value::Int(i64::from(summary.epoch))),
            ("lsn", Value::Int(int(summary.lsn)?)),
            ("closed_by", Value::Text(summary.trigger.tag())),
            ("turns", Value::Int(i64::from(summary.turns))),
            (
                "active_target",
                Value::Int(i64::from(summary.inputs.active_target)),
            ),
            ("routes_up", Value::Int(i64::from(summary.inputs.routes_up))),
            (
                "islands_held",
                Value::Int(i64::from(summary.inputs.islands_held)),
            ),
            ("state_hash", Value::Blob(&summary.state_hash.0)),
            ("search_hash", Value::Blob(&summary.search_hash.0)),
        ];
        let close = Recipe::CloseEpoch.script();
        self.write.later(close, &values, Need::Nothing)?;
        let (epoch, turns, search_hash) = (summary.epoch, summary.turns, summary.search_hash);
        self.write.event(&Event::EpochClosed {
            epoch,
            turns,
            search_hash,
        })
    }
}

/// MT-04: a group that a query returned and nobody claimed.
pub(crate) fn implicit_id(run: RunId, sealed: ContentHash, ordinal: u32) -> HypothesisId {
    HypothesisId::derive(&[&run.0, &sealed.0, b"group", &ordinal.to_le_bytes()])
}

/// Small enough to be packed here.
pub(crate) fn note_blob(note: &Note) -> Result<Packed, StoreError> {
    Ok(Packed::of(serde_json::to_vec(note)?))
}

fn stamped(row: &SqliteRow) -> Result<(Stamped, ContentHash, String), StoreError> {
    let body: String = get(row, "body_json")?;
    let event: ControlEvent = serde_json::from_str(&body)?;
    let stamped = Stamped {
        lsn: unsigned(row, "lsn")?,
        at: UnixMillis(get(row, "at_ms")?),
        event,
    };
    Ok((stamped, hash(row, "chain")?, body))
}

#[async_trait]
impl ControlStore for Databases {
    async fn inherit_lineages(
        &self,
        lineage: ContentHash,
        former: &[ContentHash],
    ) -> Result<(), StoreError> {
        ledger::link(self, lineage, former).await
    }

    async fn inherit_populations(
        &self,
        lineage: ContentHash,
        sketches: &[Vec<u8>],
        rule: PopulationRule,
    ) -> Result<Inherited, StoreError> {
        ledger::relate(self, lineage, sketches, rule).await
    }

    async fn commit(
        &self,
        lease: &Lease,
        header: &RunHeader,
        batch: &Batch,
    ) -> Result<Vec<SwarmEvent>, StoreError> {
        let mut commit = Commit {
            write: self.write(lease, batch.barrier).await?,
            run: lease.run_id,
            header,
        };
        // The log first, so that the statements of all entries come in the same few orders.
        for entry in &batch.entries {
            commit.log(entry)?;
        }
        for entry in &batch.entries {
            commit.apply(entry).await?;
        }
        let events = std::mem::take(&mut commit.write.events);
        commit.write.commit().await?;
        Ok(events)
    }

    async fn control_log(
        &self,
        run: RunId,
        lsn: u64,
        chain: ContentHash,
        limit: u32,
    ) -> Result<(Vec<Stamped>, ContentHash), StoreError> {
        let sql = "SELECT lsn, at_ms, body_json, chain FROM control_log WHERE run_id = ?1 AND lsn > ?2 ORDER BY lsn LIMIT ?3";
        let rows = sqlx::query(sql)
            .bind(run.0.as_slice())
            .bind(int(lsn)?)
            .bind(i64::from(limit))
            .fetch_all(&self.readers)
            .await
            .map_err(db)?;
        let (mut chain, mut events) = (chain, Vec::with_capacity(rows.len()));
        for row in &rows {
            let (event, stored, body) = stamped(row)?;
            chain = link(chain, event.lsn, event.at.0, event.event.kind(), &body);
            if stored != chain || event.lsn != lsn + events.len() as u64 + 1 {
                return Err(backend(format!(
                    "the control log is damaged at position {}",
                    event.lsn
                )));
            }
            events.push(event);
        }
        Ok((events, chain))
    }

    async fn epochs(
        &self,
        run: RunId,
    ) -> Result<Vec<(u32, u64, ContentHash, ContentHash)>, StoreError> {
        let sql = "SELECT epoch, closed_lsn, state_hash, search_hash FROM epochs WHERE run_id = ?1 ORDER BY epoch";
        let rows = sqlx::query(sql)
            .bind(run.0.as_slice())
            .fetch_all(&self.readers)
            .await
            .map_err(db)?;
        let epoch = |row: &SqliteRow| {
            let (state, search) = (hash(row, "state_hash")?, hash(row, "search_hash")?);
            Ok((
                unsigned(row, "epoch")? as u32,
                unsigned(row, "closed_lsn")?,
                state,
                search,
            ))
        };
        rows.iter().map(epoch).collect()
    }

    async fn tally(&self, run: RunId) -> Result<Tally, StoreError> {
        let sql = "SELECT m_run, (SELECT COUNT(*) FROM hypotheses WHERE run_id = ?1) AS hypotheses, \
                       (SELECT COUNT(*) FROM hypotheses WHERE run_id = ?1 AND status <> 'implicit') AS claims, \
                       (SELECT COUNT(*) FROM agents WHERE run_id = ?1) AS agents, \
                       (SELECT COALESCE(MAX(lsn), 0) FROM control_log WHERE run_id = ?1) AS lsn \
                   FROM runs WHERE run_id = ?1";
        let row = sqlx::query(sql)
            .bind(run.0.as_slice())
            .fetch_one(&self.readers)
            .await
            .map_err(db)?;
        Ok(Tally {
            m_run: unsigned(&row, "m_run")?,
            rows: unsigned(&row, "hypotheses")?,
            claims: unsigned(&row, "claims")?,
            agents: unsigned(&row, "agents")?,
            lsn: unsigned(&row, "lsn")?,
        })
    }

    async fn transcript(&self, agent: AgentId) -> Result<Vec<ContentHash>, StoreError> {
        let sql = "SELECT blob_hash FROM agent_messages WHERE agent_id = ?1 ORDER BY position";
        let rows = sqlx::query(sql)
            .bind(agent.0.as_slice())
            .fetch_all(&self.readers)
            .await
            .map_err(db)?;
        rows.iter().map(|row| hash(row, "blob_hash")).collect()
    }

    async fn packed(&self, blob: ContentHash) -> Result<Packed, StoreError> {
        Packed::read(&self.readers, blob).await
    }

    async fn claim(&self, hypothesis: HypothesisId) -> Result<Claim, StoreError> {
        let sql =
            "SELECT claim_json FROM hypotheses WHERE hypothesis_id = ?1 AND claim_json IS NOT NULL";
        let row = sqlx::query(sql)
            .bind(hypothesis.0.as_slice())
            .fetch_optional(&self.readers)
            .await
            .map_err(db)?;
        let row = row.ok_or_else(|| missing(format!("claim {hypothesis}")))?;
        Ok(serde_json::from_str(get(&row, "claim_json")?)?)
    }

    async fn evidence(
        &self,
        hypothesis: HypothesisId,
    ) -> Result<(TestResult, ContentHash, FalsificationReport), StoreError> {
        let sql = "SELECT candidate_json, receipt_hash, body_json FROM hypotheses \
                   JOIN verification_receipts ON subject = hypothesis_id AND kind = 'falsification' \
                   WHERE hypothesis_id = ?1 AND candidate_json IS NOT NULL ORDER BY created_ms, receipt_hash LIMIT 1";
        let row = sqlx::query(sql)
            .bind(hypothesis.0.as_slice())
            .fetch_optional(&self.readers)
            .await
            .map_err(db)?;
        let row = row.ok_or_else(|| missing(format!("evidence for {hypothesis}")))?;
        let body: state::CandidateBody = serde_json::from_str(get(&row, "candidate_json")?)?;
        let result = body
            .discovery
            .ok_or_else(|| missing(format!("a result for {hypothesis}")))?;
        Ok((
            result,
            hash(&row, "receipt_hash")?,
            serde_json::from_str(get(&row, "body_json")?)?,
        ))
    }

    async fn hypothesis_ids(&self, run: RunId) -> Result<Vec<HypothesisId>, StoreError> {
        let sql = "SELECT hypothesis_id FROM hypotheses WHERE run_id = ?1 ORDER BY hypothesis_id";
        let rows = sqlx::query(sql)
            .bind(run.0.as_slice())
            .fetch_all(&self.readers)
            .await
            .map_err(db)?;
        rows.iter()
            .map(|row| key(row, "hypothesis_id").map(HypothesisId))
            .collect()
    }

    async fn certification(&self, run: RunId) -> Result<Option<Certification>, StoreError> {
        state::certification(self, run).await
    }

    async fn reserve_attempt(
        &self,
        lease: &Lease,
        step: StepId,
        most: MicroUsd,
    ) -> Result<u64, StoreError> {
        let mut write = self.write(lease, true).await?;
        let values = [
            ("step", Value::Blob(&step.0)),
            ("spend", Value::Int(int(most.0)?)),
        ];
        let row = write.run(Recipe::ReserveAttempt, &values).await?;
        let row = row.ok_or_else(|| conflict("a step that is not running", "sent to a model"))?;
        let attempt = unsigned(&row, "attempt_id")?;
        write.commit().await?;
        Ok(attempt)
    }

    async fn settle_attempt(
        &self,
        lease: &Lease,
        attempt: u64,
        cost: MicroUsd,
    ) -> Result<(), StoreError> {
        // If this is lost, the try counts with the most that it could cost.
        let mut write = self.write(lease, false).await?;
        let values = [
            ("attempt", Value::Int(int(attempt)?)),
            ("actual_spend", Value::Int(int(cost.0)?)),
        ];
        write.run(Recipe::SettleAttempt, &values).await?;
        write.commit().await
    }

    async fn attempts(&self, run: RunId) -> Result<Vec<(StepId, u64)>, StoreError> {
        let sql = "SELECT step_id, SUM(COALESCE(billed_micro_usd, reserved_micro_usd)) AS most \
                   FROM step_attempts WHERE run_id = ?1 GROUP BY step_id ORDER BY step_id";
        let rows = sqlx::query(sql)
            .bind(run.0.as_slice())
            .fetch_all(&self.readers)
            .await
            .map_err(db)?;
        rows.iter()
            .map(|row| Ok((StepId(key(row, "step_id")?), unsigned(row, "most")?)))
            .collect()
    }

    async fn crashes(&self, run: RunId, code: ContentHash) -> Result<u32, StoreError> {
        let sql = "SELECT crashes FROM program_crashes WHERE run_id = ?1 AND code_hash = ?2";
        let row = sqlx::query(sql)
            .bind(run.0.as_slice())
            .bind(code.0.as_slice())
            .fetch_optional(&self.readers)
            .await
            .map_err(db)?;
        let crashes = row.map(|row| unsigned(&row, "crashes")).transpose()?;
        Ok(crashes.unwrap_or_default().try_into().unwrap_or(u32::MAX))
    }

    async fn count_crash(&self, lease: &Lease, code: ContentHash) -> Result<u32, StoreError> {
        let mut write = self.write(lease, true).await?;
        let values = [("code", Value::Blob(&code.0))];
        let row = write.run(Recipe::CountCrash, &values).await?;
        let row = row.ok_or_else(|| missing("the crashes of a program"))?;
        let crashes = unsigned(&row, "crashes")?;
        write.commit().await?;
        Ok(crashes.try_into().unwrap_or(u32::MAX))
    }

    async fn others(&self, run: RunId) -> Result<Vec<Other>, StoreError> {
        export::others(self, run).await
    }

    async fn totals(&self, run: RunId) -> Result<Totals, StoreError> {
        export::totals(self, run).await
    }

    async fn grounding(&self, run: RunId) -> Result<Grounding, StoreError> {
        export::grounding(self, run).await
    }

    async fn note(&self, lease: &Lease, event: &Event) -> Result<(), StoreError> {
        let mut write = self.write(lease, false).await?;
        put_command(&mut write, event).await?;
        write.commit().await
    }

    async fn answered(
        &self,
        run: RunId,
        actor: CommandActor,
        id: u64,
    ) -> Result<Option<Answered>, StoreError> {
        let sql = "SELECT payload_digest, ack_json FROM control_commands \
                   WHERE run_id = ?1 AND actor = ?2 AND command_id = ?3";
        let row = sqlx::query(sql)
            .bind(run.0.as_slice())
            .bind(tag(&actor)?)
            .bind(id.cast_signed())
            .fetch_optional(&self.readers)
            .await
            .map_err(db)?;
        let answered = |row: SqliteRow| {
            Ok(Answered {
                id,
                actor,
                digest: hash(&row, "payload_digest")?,
                ack: serde_json::from_str(get(&row, "ack_json")?)?,
            })
        };
        row.map(answered).transpose()
    }

    async fn export(&self, run: RunId) -> Result<(), StoreError> {
        export::transcripts(self, run).await
    }

    async fn run_receipt(&self, run: RunId) -> Result<Option<StoredReceipt>, StoreError> {
        let sql = "SELECT receipt_hash, schema_version, body_json FROM verification_receipts WHERE run_id = ?1 AND kind = 'run'";
        let row = sqlx::query(sql)
            .bind(run.0.as_slice())
            .fetch_optional(&self.readers)
            .await
            .map_err(db)?;
        let receipt = |row: SqliteRow| {
            Ok(StoredReceipt {
                receipt_hash: hash(&row, "receipt_hash")?,
                kind: localrsi_types::store::ReceiptKind::Run,
                subject: None,
                schema_version: unsigned(&row, "schema_version")? as u32,
                body_json: get(&row, "body_json")?,
            })
        };
        row.map(receipt).transpose()
    }

    async fn finish(&self, lease: &Lease, receipt: &StoredReceipt) -> Result<(), StoreError> {
        let mut write = self.write(lease, true).await?;
        put_receipts(&mut write, std::slice::from_ref(receipt))?;
        state::set_status(
            &mut write,
            lease.run_id,
            localrsi_types::swarm::RunStatus::Completed,
        )
        .await?;
        write.commit().await
    }

    async fn checkpoint(&self) -> Result<(), StoreError> {
        let done = Self::checkpoint(self, false).await?;
        let wal = tokio::fs::metadata(self.dir.join("state.db-wal"))
            .await
            .map_or(0, |file| file.len());
        // While a reader blocks it, the file cannot be emptied, and nobody should wait for that.
        if wal <= LARGE_WAL || !done.is_complete() {
            return Ok(());
        }
        // Emptying the file needs a moment without a writer.
        let _writer = self.writer.lock().await;
        Self::checkpoint(self, true).await.map(drop)
    }

    async fn save(&self, name: &str, body: Vec<u8>) -> Result<(), StoreError> {
        let file = self.dir.join(name);
        tokio::task::spawn_blocking(move || private::write_atomic(&file, &body))
            .await
            .map_err(backend)?
            .map_err(backend)
    }

    async fn shrink(&self) -> Result<(), StoreError> {
        self.shrink_memory().await.map(drop)
    }
}
