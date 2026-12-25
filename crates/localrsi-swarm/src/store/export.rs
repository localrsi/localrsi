//! What the end of a run reads from `state.db`: `transcripts.jsonl` and the counts of the report.

use std::{collections::HashMap, fmt::Write as _};

use localrsi_types::{
    control::{CommandAck, ControlCommand},
    error::StoreError,
    id::{AgentId, ContentHash, HypothesisId, RunId, StepId},
    swarm::{SwarmEventKind as Event, method_tag},
    verify::StatTest,
};
use serde::Serialize;
use sqlx::sqlite::SqliteRow;
use tokio::io::AsyncWriteExt;

use super::{
    access::{Packed, bytes, conflict, db, get, hash, key, unsigned, untag},
    control::{Grounding, Other, Totals},
    private,
    sqlite::{Databases, backend},
};
use crate::core::event::ControlEvent;

const FILE: &str = "transcripts.jsonl";
const SCHEMA_VERSION: u32 = 1;

/// The five kinds of spec `08`, section 2.6.
#[derive(Serialize)]
#[serde(tag = "record", rename_all = "snake_case")]
enum Line<'a> {
    Header {
        schema_version: u32,
        run_id: RunId,
        seed: u64,
        nonce_key: ContentHash,
    },
    Step {
        step_id: StepId,
        agent_id: AgentId,
        turn: u64,
        visible_epoch: u64,
        applied_epoch: u64,
        /// `null` when the turn ended without an answer. `error` then says why.
        output: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<serde_json::Value>,
        tool_deadline: bool,
        usage: localrsi_types::inference::TokenUsage,
        /// Micro-dollars. Left out when the step cost nothing.
        #[serde(skip_serializing_if = "Option::is_none")]
        spend: Option<u64>,
    },
    Stop {
        agent_id: AgentId,
        last_turn: u64,
        reason: String,
    },
    Epoch {
        epoch: u64,
        turns: u64,
        active_target: u64,
        routes: u64,
        held: u64,
        search_hash: ContentHash,
    },
    Command {
        epoch: u64,
        command_id: u64,
        #[serde(flatten)]
        command: ControlCommand,
    },
}

fn line(text: &mut String, line: &Line<'_>) -> Result<(), StoreError> {
    writeln!(text, "{}", serde_json::to_string(line)?).map_err(backend)
}

/// Whether a command can change what the search finds (CP-163).
pub(crate) const fn steers(command: &ControlCommand) -> bool {
    matches!(
        command,
        ControlCommand::BoostIsland { .. }
            | ControlCommand::MuteIsland { .. }
            | ControlCommand::TriggerEarlyFreeze
    )
}

/// One epoch at a time, so the file may be larger than the memory. Renamed into place at the end.
pub(super) async fn transcripts(store: &Databases, run: RunId) -> Result<(), StoreError> {
    let (path, part) = (store.dir.join(FILE), store.dir.join(format!("{FILE}.part")));
    let mut file = tokio::fs::File::from_std(private::create(&part).map_err(backend)?);
    let mut text = String::new();
    let first = "SELECT body_json FROM control_log WHERE run_id = ?1 AND lsn = 1";
    let first = sqlx::query(first)
        .bind(run.0.as_slice())
        .fetch_optional(&store.readers)
        .await
        .map_err(db)?;
    if let Some(row) = first {
        let ControlEvent::RunOpened { header } = serde_json::from_str(get(&row, "body_json")?)?
        else {
            return Err(conflict("a control log", "one without its first event"));
        };
        let (seed, nonce_key) = (header.seed, header.nonce_key);
        line(
            &mut text,
            &Line::Header {
                schema_version: SCHEMA_VERSION,
                run_id: run,
                seed,
                nonce_key,
            },
        )?;
    }
    let epochs = "SELECT epoch, turns, active_target, routes_up, islands_held, search_hash FROM epochs \
                  WHERE run_id = ?1 ORDER BY epoch";
    let epochs = sqlx::query(epochs)
        .bind(run.0.as_slice())
        .fetch_all(&store.readers)
        .await
        .map_err(db)?;
    for row in &epochs {
        let epoch = unsigned(row, "epoch")?;
        steps(store, run, epoch, &mut text).await?;
        commands(store, run, epoch, &mut text).await?;
        line(
            &mut text,
            &Line::Epoch {
                epoch,
                turns: unsigned(row, "turns")?,
                active_target: unsigned(row, "active_target")?,
                routes: unsigned(row, "routes_up")?,
                held: unsigned(row, "islands_held")?,
                search_hash: hash(row, "search_hash")?,
            },
        )?;
        file.write_all(text.as_bytes()).await.map_err(backend)?;
        text.clear();
    }
    // ARC-45: a replay ends each of them there.
    let stops = "SELECT agent_id, next_step, stop_reason FROM agents WHERE run_id = ?1 AND stop_reason IS NOT NULL ORDER BY agent_id";
    let stops = sqlx::query(stops)
        .bind(run.0.as_slice())
        .fetch_all(&store.readers)
        .await
        .map_err(db)?;
    for row in &stops {
        line(
            &mut text,
            &Line::Stop {
                agent_id: AgentId(key(row, "agent_id")?),
                last_turn: unsigned(row, "next_step")?,
                reason: get(row, "stop_reason")?,
            },
        )?;
    }
    file.write_all(text.as_bytes()).await.map_err(backend)?;
    file.sync_all().await.map_err(backend)?;
    drop(file);
    tokio::fs::rename(&part, &path).await.map_err(backend)?;
    private::sync_dir(&store.dir).map_err(backend)
}

async fn steps(
    store: &Databases,
    run: RunId,
    epoch: u64,
    text: &mut String,
) -> Result<(), StoreError> {
    // The rows of one turn share its index.
    let sql = "SELECT step_id, agent_id, step_index, visible_epoch, output_hash, error_json, prompt_tokens, cached_tokens, \
                      completion_tokens, spend, (SELECT MAX(tool.tool_deadline) FROM steps AS tool \
                          WHERE tool.agent_id = steps.agent_id AND tool.step_index = steps.step_index) AS deadline \
               FROM steps WHERE run_id = ?1 AND applied_epoch = ?2 ORDER BY step_id";
    let rows = sqlx::query(sql)
        .bind(run.0.as_slice())
        .bind(super::access::int(epoch)?)
        .fetch_all(&store.readers)
        .await
        .map_err(db)?;
    for row in &rows {
        let output = match bytes::<32>(row, "output_hash")? {
            Some(hash) => Some(
                Packed::read(&store.readers, ContentHash(hash))
                    .await?
                    .unpack()?,
            ),
            None => None,
        };
        let output = output.as_deref().map(String::from_utf8_lossy);
        let error: Option<&str> = get(row, "error_json")?;
        line(
            text,
            &Line::Step {
                step_id: StepId(key(row, "step_id")?),
                agent_id: AgentId(key(row, "agent_id")?),
                turn: unsigned(row, "step_index")?,
                visible_epoch: unsigned(row, "visible_epoch")?,
                applied_epoch: epoch,
                output: output.as_deref(),
                error: error.map(serde_json::from_str).transpose()?,
                tool_deadline: unsigned(row, "deadline")? != 0,
                usage: localrsi_types::inference::TokenUsage {
                    prompt_tokens: unsigned(row, "prompt_tokens")? as u32,
                    cached_prompt_tokens: unsigned(row, "cached_tokens")? as u32,
                    completion_tokens: unsigned(row, "completion_tokens")? as u32,
                },
                spend: Some(unsigned(row, "spend")?).filter(|spend| *spend > 0),
            },
        )?;
    }
    Ok(())
}

async fn commands(
    store: &Databases,
    run: RunId,
    epoch: u64,
    text: &mut String,
) -> Result<(), StoreError> {
    let sql = "SELECT body_json FROM control_log WHERE run_id = ?1 AND epoch = ?2 AND kind = 'operator' ORDER BY lsn";
    let rows = sqlx::query(sql)
        .bind(run.0.as_slice())
        .bind(super::access::int(epoch)?)
        .fetch_all(&store.readers)
        .await
        .map_err(db)?;
    for row in &rows {
        if let ControlEvent::Operator { id, command, .. } =
            serde_json::from_str(get(row, "body_json")?)?
            && steers(&command)
        {
            line(
                text,
                &Line::Command {
                    epoch,
                    command_id: id,
                    command: *command,
                },
            )?;
        }
    }
    Ok(())
}

async fn events(store: &Databases, run: RunId, kind: &str) -> Result<Vec<Event>, StoreError> {
    let sql = "SELECT body_json FROM run_events WHERE run_id = ?1 AND event = ?2 ORDER BY seq";
    let rows = sqlx::query(sql)
        .bind(run.0.as_slice())
        .bind(kind.to_owned())
        .fetch_all(&store.readers)
        .await
        .map_err(db)?;
    rows.iter()
        .map(|row| Ok(serde_json::from_str(get(row, "body_json")?)?))
        .collect()
}

pub(super) async fn others(store: &Databases, run: RunId) -> Result<Vec<Other>, StoreError> {
    let mut checks = HashMap::new();
    for event in events(store, run, "refuted").await? {
        if let Event::Refuted {
            hypothesis_id,
            check,
        } = event
        {
            // The first one counts. Later ones only confirm it.
            checks.entry(hypothesis_id).or_insert(check);
        }
    }
    let sql = "SELECT hypothesis_id, status, p_log10, effect, claim_json ->> '$.lineage.entity.name' AS entity, \
                      claim_json ->> '$.lineage.measure' AS measure, claim_json -> '$.test' AS test \
               FROM hypotheses WHERE run_id = ?1 AND status IN ('candidate', 'refuted', 'survived') \
                   AND status <> 'implicit' \
               ORDER BY p_log10 IS NULL, p_log10, hypothesis_id";
    let rows = sqlx::query(sql)
        .bind(run.0.as_slice())
        .fetch_all(&store.readers)
        .await
        .map_err(db)?;
    let other = |row: &SqliteRow| {
        let hypothesis = HypothesisId(key(row, "hypothesis_id")?);
        let test: StatTest = serde_json::from_str(get(row, "test")?)?;
        Ok(Other {
            hypothesis,
            entity: get(row, "entity")?,
            measure: get(row, "measure")?,
            method: method_tag(&test).to_owned(),
            p_log10: get(row, "p_log10")?,
            effect: get(row, "effect")?,
            status: untag(get(row, "status")?)?,
            check: checks.get(&hypothesis).copied(),
        })
    };
    rows.iter().map(other).collect()
}

pub(super) async fn totals(store: &Databases, run: RunId) -> Result<Totals, StoreError> {
    let sql = "SELECT (SELECT COUNT(*) FROM agents WHERE run_id = ?1 AND role = 'scout') AS scouts, \
                      (SELECT COUNT(*) FROM agents WHERE run_id = ?1 AND role = 'skeptic') AS skeptics, \
                      (SELECT COUNT(*) FROM agents WHERE run_id = ?1 AND phase = 'quarantined') AS quarantined, \
                      (SELECT COUNT(*) FROM steps WHERE run_id = ?1 AND applied_epoch IS NOT NULL) AS turns, \
                      (SELECT COUNT(*) FROM epochs WHERE run_id = ?1) AS epochs, \
                      (SELECT COUNT(*) FROM hypotheses WHERE run_id = ?1 AND status IN \
                          ('candidate', 'refuted', 'survived', 'finalist', 'certified', 'vault_rejected') \
                          AND status <> 'implicit') AS candidates";
    let row = sqlx::query(sql)
        .bind(run.0.as_slice())
        .fetch_one(&store.readers)
        .await
        .map_err(db)?;
    let refused = "SELECT json_extract(body_json, '$.body.outcome.result.cause') AS cause, COUNT(*) AS turns \
                   FROM control_log WHERE run_id = ?1 AND kind = 'turn_ended' \
                       AND json_extract(body_json, '$.body.outcome.result.action') = 'invalid' \
                   GROUP BY cause ORDER BY turns DESC, cause";
    let refused = sqlx::query(refused)
        .bind(run.0.as_slice())
        .fetch_all(&store.readers)
        .await
        .map_err(db)?;
    let refused = refused.iter().map(|row| {
        let cause: Option<String> = get(row, "cause")?;
        Ok((cause.map(untag).transpose()?, unsigned(row, "turns")?))
    });
    let commands = events(store, run, "operator_command").await?;
    let steered = commands.iter().filter(|event| {
        matches!(event, Event::OperatorCommand { command, ack, .. }
            if steers(command) && !matches!(ack, CommandAck::Refused { .. }))
    });
    Ok(Totals {
        scouts: unsigned(&row, "scouts")?,
        skeptics: unsigned(&row, "skeptics")?,
        quarantined: unsigned(&row, "quarantined")?,
        turns: unsigned(&row, "turns")?,
        epochs: unsigned(&row, "epochs")?,
        candidates: unsigned(&row, "candidates")?,
        steered: steered.count() as u64,
        refused: refused.collect::<Result<_, StoreError>>()?,
    })
}

pub(super) async fn grounding(store: &Databases, run: RunId) -> Result<Grounding, StoreError> {
    let sql = "SELECT COALESCE(SUM(json_extract(body_json, '$.total')), 0) AS cited, \
                      COALESCE(SUM(json_extract(body_json, '$.grounded')), 0) AS grounded \
               FROM verification_receipts WHERE run_id = ?1 AND kind = 'grounding'";
    let row = sqlx::query(sql)
        .bind(run.0.as_slice())
        .fetch_one(&store.readers)
        .await
        .map_err(db)?;
    Ok(Grounding {
        cited: unsigned(&row, "cited")?,
        grounded: unsigned(&row, "grounded")?,
    })
}
