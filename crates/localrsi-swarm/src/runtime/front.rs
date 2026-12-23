//! What stays of the coordinator once no agent can run: the lease, the observers, and answers to
//! operator commands.

use std::{sync::Arc, time::Duration};

use localrsi_types::{
    control::{CommandAck, CommandEnvelope, CommandRefusal, ControlCommand},
    error::StoreError,
    schema,
    store::{Lease, RunStore},
    swarm::{RunPhase, RunStatus, SwarmEvent, SwarmEventKind},
    time::Clock,
};
use tokio::sync::{Mutex, broadcast, mpsc};
use tokio_util::task::AbortOnDropHandle;

use super::coordinator::{LEASE_MS, Ports};
use crate::{
    PendingCommand, SnapshotWriter, core::state::payload_digest, store::control::ControlStore,
};

const RENEW: Duration = Duration::from_secs(5);
const PAGE: u32 = 256;

/// Sends each stored event once, in order.
struct Relay {
    runs: Arc<dyn RunStore>,
    lease: Lease,
    events: broadcast::Sender<SwarmEvent>,
    sent: Mutex<u64>,
}

impl Relay {
    async fn catch_up(&self) -> Result<u64, StoreError> {
        let mut sent = self.sent.lock().await;
        loop {
            let events = self.runs.events(self.lease.run_id, *sent, PAGE).await?;
            let more = events.len() == PAGE as usize;
            for event in events {
                *sent = event.seq;
                // Nobody has to listen.
                drop(self.events.send(event));
            }
            if !more {
                return Ok(*sent);
            }
        }
    }
}

/// Dropping it ends its task.
pub(crate) struct Front {
    relay: Arc<Relay>,
    snapshots: SnapshotWriter,
    clock: Arc<dyn Clock>,
    _keeper: AbortOnDropHandle<()>,
}

impl Front {
    pub(crate) async fn start(ports: Ports, lease: &Lease) -> Result<Self, StoreError> {
        let Ports {
            store,
            runs,
            events,
            snapshots,
            commands,
            clock,
            ..
        } = ports;
        let sent = Mutex::new(runs.run(lease.run_id).await?.last_seq);
        let relay = Arc::new(Relay {
            runs,
            lease: lease.clone(),
            events,
            sent,
        });
        let keeper = keep(Arc::clone(&relay), store, commands);
        Ok(Self {
            relay,
            snapshots,
            clock,
            _keeper: AbortOnDropHandle::new(tokio::spawn(keeper)),
        })
    }

    /// Observers see a stored change of the phase or the status.
    pub(crate) async fn show(&self, phase: RunPhase, status: RunStatus) -> Result<(), StoreError> {
        let seq = self.relay.catch_up().await?;
        self.snapshots.update(|view| {
            (view.phase, view.status, view.seq) = (phase, status, seq);
            view.at = self.clock.now();
        });
        Ok(())
    }
}

async fn keep(
    relay: Arc<Relay>,
    store: Arc<dyn ControlStore>,
    mut commands: mpsc::Receiver<PendingCommand>,
) {
    let mut renewal = tokio::time::interval(RENEW);
    let mut open = true;
    loop {
        tokio::select! {
            _ = renewal.tick() => {
                // A lost lease also fails the next write, which ends the run with an error.
                if let Err(error) = relay.runs.renew_lease(&relay.lease, LEASE_MS).await {
                    tracing::warn!(%error, "the lease was not renewed");
                }
            }
            command = commands.recv(), if open => match command {
                None => open = false,
                Some((envelope, answer)) => {
                    let _ = answer.send(reply(&relay, &*store, envelope).await);
                }
            }
        }
    }
}

/// CP-161, and for a new command CP-162: nothing can be steered after the freeze. The attempt is
/// recorded all the same.
async fn reply(relay: &Relay, store: &dyn ControlStore, envelope: CommandEnvelope) -> CommandAck {
    let refuse = |reason| CommandAck::Refused { reason };
    if envelope.schema_version != schema::CONTROL_COMMAND {
        return refuse(CommandRefusal::OutOfRange);
    }
    let (run, actor) = (relay.lease.run_id, envelope.actor);
    match store.answered(run, actor, envelope.command_id).await {
        Ok(Some(known)) => return known.repeat(payload_digest(&envelope.command)),
        Ok(None) => {}
        Err(error) => {
            tracing::warn!(%error, "the answers to earlier commands cannot be read");
            return refuse(CommandRefusal::Busy);
        }
    }
    let reason = match &envelope.command {
        ControlCommand::BoostIsland { .. }
        | ControlCommand::MuteIsland { .. }
        | ControlCommand::SetLlmConcurrency { .. }
        | ControlCommand::TriggerEarlyFreeze => CommandRefusal::Frozen,
        ControlCommand::Pause
        | ControlCommand::Resume
        | ControlCommand::DrainGracefully
        | ControlCommand::DumpDiagnostics => CommandRefusal::WrongPhase,
    };
    let ack = refuse(reason);
    let event = SwarmEventKind::OperatorCommand {
        command_id: envelope.command_id,
        actor: envelope.actor,
        command: envelope.command,
        ack,
    };
    let noted = store.note(&relay.lease, &event).await;
    match noted.and(relay.catch_up().await.map(drop)) {
        Ok(()) => ack,
        Err(error) => {
            tracing::warn!(%error, "an operator command could not be recorded");
            refuse(CommandRefusal::Busy)
        }
    }
}
