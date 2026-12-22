//! `RolloutPool::generate` over the lease table.

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use futures_util::future;
use localrsi_types::{
    cluster::{Rollout, RolloutBatch, RolloutTask},
    error::{ClusterError, ErrorClass, ErrorReport},
    id::{BatchId, NodeId},
    schema,
};
use proto::submit_turn_result_request::Result as Outcome;
use tokio::time::Instant;

use crate::{
    hub::{Hub, OpenError},
    identity::{refused, transport},
    lease::{Settled, Turn, TurnFailure},
    proto,
    staleness::Offer,
    turn_backend::outcome,
    wire,
};

/// Completion tokens per batch: about 50 KB on the wire.
const BATCH_TOKENS: usize = 7_000;
/// Tries of a turn whose worker reported a passing failure. Lost workers are counted elsewhere.
const TRIES: u32 = 3;
/// `generate` gives up after this long without a single connected worker.
const DESERTED: Duration = Duration::from_secs(60);

struct Finished {
    node: NodeId,
    adapter_version: u64,
    rollout: Rollout,
    granted: i64,
    finished: i64,
}

fn lost(failure: &TurnFailure) -> ClusterError {
    match *failure {
        TurnFailure::Exhausted => transport("every worker that took a turn was lost"),
        TurnFailure::StaleAdapter { version, current } => {
            ClusterError::StaleAdapter { version, current }
        }
    }
}

async fn run(hub: &Arc<Hub>, task: RolloutTask) -> Result<Finished, ClusterError> {
    let adapter_version = task.adapter_version;
    let mut tries = 0;
    loop {
        tries += 1;
        let turn = Turn {
            task: task.clone(),
            run_epoch: hub.epoch,
            json_schema: None,
            token_logprobs: true,
            hint: None,
            deadline: None,
        };
        let (mut events, _guard) = hub.open(turn).map_err(|error| match error {
            OpenError::AlreadyOpen => refused("a step is already being generated"),
            OpenError::Version { version, current } => {
                ClusterError::StaleAdapter { version, current }
            }
        })?;
        let Settled {
            node,
            result,
            granted,
            finished,
        } = outcome(&mut events)
            .await
            .map_err(|failure| lost(&failure))?;
        match result {
            Outcome::Output(output) => {
                // The service checked the trace before it accepted the result.
                let trace = output.trace.ok_or_else(|| transport("no token trace"))?;
                return Ok(Finished {
                    node,
                    adapter_version,
                    rollout: wire::rollout_from_wire(trace).map_err(transport)?,
                    granted,
                    finished,
                });
            }
            Outcome::ErrorJson(json) => {
                let report: ErrorReport = serde_json::from_str(&json).map_err(transport)?;
                if report.class != ErrorClass::Transient || tries >= TRIES {
                    return Err(transport(format!("a worker failed: {}", report.code)));
                }
                tokio::time::sleep(Duration::from_millis(100 << tries)).await;
            }
        }
    }
}

/// Resolves when no worker was connected for [`DESERTED`].
async fn deserted(hub: &Hub) {
    let mut since = Instant::now();
    while since.elapsed() < DESERTED {
        tokio::time::sleep(Duration::from_secs(1)).await;
        if hub.core().nodes.values().any(|node| node.session.is_some()) {
            since = Instant::now();
        }
    }
}

/// Every task has a rollout when this returns. The exception is FR-081: if an adapter was
/// published meanwhile, rollouts that fell behind the limit are dropped and counted.
pub(crate) async fn generate(
    hub: &Arc<Hub>,
    tasks: Vec<RolloutTask>,
) -> Result<Vec<RolloutBatch>, ClusterError> {
    let oldest = tasks.iter().map(|task| task.adapter_version).min();
    if let Some(version) = oldest {
        let core = hub.core();
        let current = core.current;
        if !matches!(core.gate.judge(current, version), Offer::Fresh { .. }) {
            return Err(ClusterError::StaleAdapter { version, current });
        }
    }
    // Dropping this future drops every turn guard, which cancels the turns on the workers.
    let work = future::try_join_all(tasks.into_iter().map(|task| run(hub, task)));
    let finished = tokio::select! {
        finished = work => finished?,
        () = deserted(hub) => return Err(transport("no rollout worker is connected")),
        () = hub.stop.cancelled() => return Err(transport("the coordinator is shutting down")),
    };

    // One batch per node and version, in task order, split at about 50 KB.
    let mut groups: BTreeMap<(NodeId, u64), Vec<Vec<Finished>>> = BTreeMap::new();
    for turn in finished {
        let batches = groups.entry((turn.node, turn.adapter_version)).or_default();
        let size = |batch: &[Finished]| -> usize {
            batch
                .iter()
                .map(|turn| turn.rollout.completion.tokens().len())
                .sum()
        };
        let next = turn.rollout.completion.tokens().len();
        match batches.last_mut() {
            Some(batch) if size(batch) + next <= BATCH_TOKENS => batch.push(turn),
            _ => batches.push(vec![turn]),
        }
    }
    let mut core = hub.core();
    let current = core.current;
    let mut accepted = vec![];
    for ((node, version), batches) in groups {
        for turns in batches {
            match core.gate.judge(current, version) {
                Offer::Fresh { lag } => core.gate.count_accepted(lag),
                Offer::Stale | Offer::Future => {
                    core.gate.report.stale_dropped += 1;
                    continue;
                }
            }
            let ordinal = core.next_batch;
            core.next_batch += 1;
            let start = turns.iter().map(|turn| turn.granted).min().unwrap_or(0);
            let end = turns.iter().map(|turn| turn.finished).max().unwrap_or(0);
            let tokenizer_hash = core
                .nodes
                .get(&node)
                .map(|entry| entry.tokenizer)
                .ok_or_else(|| refused("a node was removed while it generated"))?;
            accepted.push(RolloutBatch {
                schema_version: schema::ROLLOUT_BATCH,
                batch_id: BatchId::derive(&[&node.0, &hub.job_id.0, &ordinal.to_le_bytes()]),
                job_id: hub.job_id,
                node_id: node,
                adapter_version: version,
                adapter_hash: core.hashes.get(&version).copied(),
                tokenizer_hash,
                rollouts: turns.into_iter().map(|turn| turn.rollout).collect(),
                generation_ms: u64::try_from(end - start).unwrap_or(0),
            });
        }
    }
    match (accepted.is_empty(), oldest) {
        (true, Some(version)) => Err(ClusterError::StaleAdapter { version, current }),
        _ => Ok(accepted),
    }
}
