//! Tasks between the swarm and the screen.
//!
//! They run on the runtime and never on the drawing thread. If the terminal stalls, their
//! bounded channels fill, the broadcast receiver lags, and the events are read from the store
//! later. The swarm does not notice (CP-114 to CP-116).

use std::{sync::Arc, time::Duration};

use localrsi_types::{
    control::{CommandAck, CommandEnvelope, ControlPort},
    error::StoreError,
    id::RunId,
    store::RunStore,
    swarm::SwarmEvent,
};
use tokio::{
    sync::{broadcast, mpsc},
    time::sleep,
};

use crate::meter::{self, Meter};

const PAGE: u32 = 512;
/// Between two looks at the store when no events arrive by themselves.
const POLL: Duration = Duration::from_millis(500);
const RETRIES: u32 = 3;

#[derive(Debug, Default)]
pub struct Batch {
    pub events: Vec<SwarmEvent>,
    /// Sequence numbers that neither the channel nor the store had.
    pub missed: u64,
    /// The history is complete up to here.
    pub caught_up: bool,
}

impl Batch {
    pub fn heap_bytes(&self) -> usize {
        meter::vec(&self.events)
    }
}

/// Follows the event log from its start, without gaps while the store is readable.
pub struct Follower {
    run_id: RunId,
    runs: Arc<dyn RunStore>,
    out: mpsc::Sender<Batch>,
    meter: Arc<Meter>,
    last: u64,
}

/// The screen is gone.
struct Closed;

impl Follower {
    #[must_use]
    pub fn new(
        run_id: RunId,
        runs: Arc<dyn RunStore>,
        out: mpsc::Sender<Batch>,
        meter: Arc<Meter>,
    ) -> Self {
        Self {
            run_id,
            runs,
            out,
            meter,
            last: 0,
        }
    }

    pub async fn run(mut self, live: Option<broadcast::Receiver<SwarmEvent>>) {
        let _ = self.follow(live).await;
    }

    async fn follow(
        &mut self,
        live: Option<broadcast::Receiver<SwarmEvent>>,
    ) -> Result<(), Closed> {
        self.catch_up().await?;
        if let Some(mut live) = live {
            self.follow_live(&mut live).await?;
        }
        loop {
            sleep(POLL).await;
            self.catch_up().await?;
        }
    }

    async fn follow_live(
        &mut self,
        live: &mut broadcast::Receiver<SwarmEvent>,
    ) -> Result<(), Closed> {
        loop {
            let mut batch = Batch::default();
            match live.recv().await {
                Ok(event) => self.accept(event, &mut batch).await?,
                Err(broadcast::error::RecvError::Lagged(_)) => self.catch_up().await?,
                Err(broadcast::error::RecvError::Closed) => return Ok(()),
            }
            while batch.events.len() < PAGE as usize {
                match live.try_recv() {
                    Ok(event) => self.accept(event, &mut batch).await?,
                    // The next `recv` reports a lag or the end again, or waits.
                    Err(broadcast::error::TryRecvError::Lagged(_)) => {
                        self.send(std::mem::take(&mut batch)).await?;
                        self.catch_up().await?;
                    }
                    Err(_) => break,
                }
            }
            self.send(batch).await?;
        }
    }

    async fn accept(&mut self, event: SwarmEvent, batch: &mut Batch) -> Result<(), Closed> {
        if event.run_id != self.run_id || event.seq <= self.last {
            return Ok(());
        }
        if event.seq > self.last + 1 {
            self.send(std::mem::take(batch)).await?;
            self.catch_up().await?;
            if event.seq <= self.last {
                return Ok(());
            }
            batch.missed += event.seq - self.last - 1;
        }
        self.last = event.seq;
        batch.events.push(event);
        Ok(())
    }

    async fn catch_up(&mut self) -> Result<(), Closed> {
        let mut failures = 0;
        loop {
            match self.runs.events(self.run_id, self.last, PAGE).await {
                Ok(events) => {
                    let full = events.len() >= PAGE as usize;
                    let mut batch = Batch {
                        caught_up: !full,
                        ..Batch::default()
                    };
                    for event in events {
                        if event.seq > self.last {
                            batch.missed += event.seq - self.last - 1;
                            self.last = event.seq;
                            batch.events.push(event);
                        }
                    }
                    let progress = !batch.events.is_empty();
                    self.send(batch).await?;
                    if !full || !progress {
                        return Ok(());
                    }
                }
                Err(StoreError::NotImplemented(_)) => return Ok(()),
                Err(_) if failures < RETRIES => {
                    failures += 1;
                    sleep(POLL / 4).await;
                }
                // The poller shows the error of the store.
                Err(_) => return Ok(()),
            }
        }
    }

    /// Waits for the screen, never for the swarm.
    async fn send(&self, batch: Batch) -> Result<(), Closed> {
        if batch.events.is_empty() && batch.missed == 0 && !batch.caught_up {
            return if self.out.is_closed() {
                Err(Closed)
            } else {
                Ok(())
            };
        }
        let place = self.out.reserve().await.map_err(|_| Closed)?;
        self.meter.batch_sent(batch.heap_bytes());
        place.send(batch);
        Ok(())
    }
}

/// Submits commands one after the other, in the order of the keys.
pub async fn send_commands(
    control: Arc<dyn ControlPort>,
    mut commands: mpsc::Receiver<CommandEnvelope>,
    acks: mpsc::Sender<(u64, CommandAck)>,
) {
    while let Some(envelope) = commands.recv().await {
        let id = envelope.command_id;
        let ack = control.submit(envelope).await;
        if acks.send((id, ack)).await.is_err() {
            return;
        }
    }
}
