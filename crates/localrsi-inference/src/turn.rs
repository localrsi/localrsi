//! One running completion, from the response head to `Finished`.

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use futures_util::stream;
use localrsi_types::{
    error::InferenceError,
    id::{AgentId, StepId},
    inference::{CompletionChunk, CompletionStream},
};
use tokio::time::{Instant, timeout_at};

use crate::{
    adapter::AdapterLease,
    admission::{Admission, Permit},
    affinity::{SlotLease, SlotTable},
    assemble::{Assembler, Conclusion, Progress},
    breaker::{Breaker, Pass, Verdict},
    budget::{Bill, CostSource, NanoUsd},
    config::RouterConfig,
    connection::Connection,
    failure::{Failure, millis},
    journal::Recorded,
    sse,
    telemetry::{StopCause, Telemetry, TurnReport, since_ms},
    transport::Body,
};

/// Raw bytes of one response, on top of what `max_tokens` can need.
const STREAM_BASE: u64 = 4 * 1024 * 1024;
/// A frame with one token, its IDs and log-probabilities.
const STREAM_PER_TOKEN: u64 = 4 * 1024;

/// State that all requests of a router share.
pub(crate) struct Shared {
    pub connection: Connection,
    pub config: RouterConfig,
    pub admission: Arc<Admission>,
    pub breaker: Arc<Breaker>,
    pub slots: Option<Arc<SlotTable>>,
    telemetry: Mutex<Telemetry>,
    started: Instant,
}

impl Shared {
    pub fn new(
        connection: Connection,
        config: RouterConfig,
        slots: u32,
        table: Option<Arc<SlotTable>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            admission: Admission::new(config.seed, slots),
            breaker: Breaker::new(config.breaker),
            slots: table,
            telemetry: Mutex::new(Telemetry::new(slots, connection.context_tokens)),
            started: Instant::now(),
            connection,
            config,
        })
    }

    pub fn telemetry<T>(&self, f: impl FnOnce(&mut Telemetry) -> T) -> T {
        f(&mut self
            .telemetry
            .lock()
            .unwrap_or_else(PoisonError::into_inner))
    }

    pub fn now_ms(&self) -> u64 {
        since_ms(self.started)
    }

    /// Tells breaker and admission about a failed try.
    pub fn settle(&self, failure: &Failure, permit: &Permit, pass: Pass) {
        // A local server that is killed for its memory sends no error. The connections break
        // while it is busy (`08`, section 8.3).
        let (active, limit) = (self.admission.active(), self.admission.limit());
        let killed = matches!(failure, Failure::Reset(_))
            && self.connection.loopback
            && active >= 2
            && 2 * active > limit;
        if killed || matches!(failure, Failure::OutOfMemory { .. }) {
            permit.out_of_memory();
            pass.record(Verdict::Neutral);
        } else {
            pass.record(failure.verdict());
        }
        // Whatever happened, the server may have restarted or dropped its cache.
        if matches!(
            failure,
            Failure::Connect(_) | Failure::Reset(_) | Failure::OutOfMemory { .. }
        ) {
            self.telemetry(Telemetry::forget);
            if let Some(slots) = &self.slots {
                slots.forget();
            }
        }
    }
}

/// Facts for the report, known before the stream starts.
pub(crate) struct Ticket {
    pub step: StepId,
    pub agent: Option<AgentId>,
    pub prefix: [u64; 4],
    pub begun: Instant,
    pub deadline: Instant,
    pub attempts: u32,
    pub kv_clock: u64,
    pub max_tokens: u32,
    /// Charged for earlier tries.
    pub charged: NanoUsd,
}

/// Everything a request holds. Released together, before the caller sees the last chunk.
pub(crate) struct Lease {
    pub permit: Permit,
    pub pass: Pass,
    pub slot: Option<SlotLease>,
    pub adapter: Option<AdapterLease>,
    pub bill: Bill,
    /// The same call in the journal of the run.
    pub entry: Option<Recorded>,
}

/// Records what a call did cost. The most that it can cost is on disk already.
fn settle(entry: Option<Recorded>, (cost, source): (NanoUsd, CostSource)) {
    if let Some(entry) = entry.filter(|_| source != CostSource::UpperBound) {
        entry.settle_later(cost);
    }
}

pub(crate) enum Mode {
    Events(sse::Parser),
    /// A response without `stream`, collected until it is complete.
    Whole(Vec<u8>),
}

/// Owns the connection. There is no background task: dropping the stream drops this, which closes
/// the connection and frees slot, adapter and breaker at once.
pub(crate) struct Turn {
    shared: Arc<Shared>,
    ticket: Ticket,
    lease: Option<Lease>,
    body: Option<Body>,
    mode: Mode,
    assembler: Assembler,
    ready: VecDeque<Result<CompletionChunk, InferenceError>>,
    received: u64,
    first_token_ms: Option<u64>,
    /// Limit of the current phase, and what it waits for.
    limit: (Instant, &'static str, Duration),
}

impl Turn {
    pub fn new(
        shared: Arc<Shared>,
        ticket: Ticket,
        lease: Lease,
        body: Body,
        mode: Mode,
        assembler: Assembler,
        first_token: (Instant, Duration),
    ) -> Self {
        let limit = match mode {
            Mode::Events(_) => (first_token.0, "first token", first_token.1),
            // Nothing arrives before the end, so only the deadline applies.
            Mode::Whole(_) => (ticket.deadline, "response", Duration::ZERO),
        };
        Self {
            shared,
            ticket,
            lease: Some(lease),
            body: Some(body),
            mode,
            assembler,
            ready: VecDeque::new(),
            received: 0,
            first_token_ms: None,
            limit,
        }
    }

    pub fn into_stream(self) -> CompletionStream {
        Box::pin(stream::unfold(self, async |mut turn| {
            loop {
                if let Some(item) = turn.ready.pop_front() {
                    return Some((item, turn));
                }
                turn.lease.as_ref()?;
                turn.step().await;
            }
        }))
    }

    async fn step(&mut self) {
        let Some(body) = &mut self.body else {
            return self.end(Err(Failure::Protocol("no response body".to_owned())));
        };
        let (at, waiting_for, limit) = self.limit;
        let chunk = tokio::select! {
            biased;
            () = self.shared.config.shutdown.cancelled() => Err(Failure::Shutdown),
            chunk = timeout_at(at.min(self.ticket.deadline), body.chunk()) => match chunk {
                Ok(chunk) => chunk.map_err(Failure::from),
                // The text is complete. Only the usage record is late.
                Err(_) if self.assembler.finished() => return self.end(Ok(())),
                Err(_) if at < self.ticket.deadline => Err(Failure::Stalled { waiting_for, limit }),
                Err(_) => Err(Failure::Deadline),
            },
        };
        match chunk {
            Ok(Some(bytes)) => match self.receive(&bytes) {
                Ok(false) => {}
                Ok(true) => self.end(Ok(())),
                Err(failure) => self.end(Err(failure)),
            },
            Ok(None) => {
                let result = self.closed();
                self.end(result);
            }
            // The server may close carelessly once it has sent everything.
            Err(Failure::Reset(_)) if self.assembler.finished() => self.end(Ok(())),
            Err(failure) => self.end(Err(failure)),
        }
    }

    /// `true` when nothing more is needed.
    fn receive(&mut self, bytes: &[u8]) -> Result<bool, Failure> {
        self.received += bytes.len() as u64;
        let most = STREAM_BASE + STREAM_PER_TOKEN * u64::from(self.ticket.max_tokens);
        if self.received > most {
            return Err(Failure::Protocol("the response is too long".to_owned()));
        }
        let mut events = VecDeque::new();
        match &mut self.mode {
            Mode::Whole(body) => {
                body.extend_from_slice(bytes);
                return Ok(false);
            }
            Mode::Events(parser) => {
                let pushed = parser.push(bytes, &mut events);
                pushed.map_err(|_| Failure::Protocol("a stream line is too long".to_owned()))?;
            }
        }
        self.events(&events)
    }

    fn events(&mut self, events: &VecDeque<sse::Event>) -> Result<bool, Failure> {
        let mut chunks = VecDeque::new();
        let mut stop = false;
        let mut result = Ok(());
        for event in events {
            let scrubber = &self.shared.connection.scrubber;
            match self.assembler.event(event, scrubber, &mut chunks) {
                Ok(Progress::Quiet) => {}
                Ok(Progress::Token) => {
                    let first = || since_ms(self.ticket.begun);
                    self.first_token_ms.get_or_insert_with(first);
                    let gap = self.shared.config.timeouts.between_tokens;
                    self.limit = (Instant::now() + gap, "next token", gap);
                }
                Ok(Progress::Done | Progress::Loop) => stop = true,
                Err(failure) => result = Err(failure),
            }
            if stop || result.is_err() {
                break;
            }
        }
        if self.assembler.finished() {
            let wait = self.shared.config.timeouts.usage;
            self.limit = (Instant::now() + wait, "usage", wait);
            // Usage normally follows the finish reason. When it has come, `[DONE]` adds nothing.
            stop |= self.assembler.has_usage();
        }
        self.ready.extend(chunks.into_iter().map(Ok));
        result.map(|()| stop)
    }

    /// The server ended the response.
    fn closed(&mut self) -> Result<(), Failure> {
        let mut events = VecDeque::new();
        match &mut self.mode {
            Mode::Whole(body) => {
                let body = std::mem::take(body);
                let mut chunks = VecDeque::new();
                let scrubber = &self.shared.connection.scrubber;
                self.assembler.whole(&body, scrubber, &mut chunks)?;
                self.ready.extend(chunks.into_iter().map(Ok));
                return Ok(());
            }
            Mode::Events(parser) => {
                let finished = parser.finish(&mut events);
                finished.map_err(|_| Failure::Protocol("a stream event is too long".to_owned()))?;
            }
        }
        self.events(&events)?;
        if self.assembler.finished() || self.assembler.decode_loop.is_some() {
            Ok(())
        } else {
            Err(Failure::Reset(
                "the stream ended before the finish reason".to_owned(),
            ))
        }
    }

    fn end(&mut self, result: Result<(), Failure>) {
        // Closes the connection. After a decode loop this is what stops the server.
        self.body = None;
        let Some(Lease {
            permit,
            pass,
            slot,
            adapter,
            bill,
            entry,
        }) = self.lease.take()
        else {
            return;
        };
        let held = (slot, adapter);
        let shared = self.shared.clone();
        let scrubber = &shared.connection.scrubber;
        let concluded = result.and_then(|()| {
            let mut chunks = VecDeque::new();
            let conclusion = self.assembler.conclude(scrubber, &mut chunks)?;
            self.ready.extend(chunks.into_iter().map(Ok));
            Ok(conclusion)
        });
        match concluded {
            Ok(conclusion) => {
                let stop = match self.assembler.decode_loop {
                    Some(found) => {
                        tracing::warn!(
                            step = %self.ticket.step,
                            period = found.period,
                            repeats = found.repeats,
                            "stopped a decode loop"
                        );
                        StopCause::DecodeLoop(found)
                    }
                    None => StopCause::Model(conclusion.reason),
                };
                let usage = (!conclusion.estimated).then_some(conclusion.usage);
                let cost = bill.settle(usage, self.assembler.cost);
                settle(entry, cost);
                self.report(&held, stop, Some(&conclusion), cost);
                shared.admission.succeeded();
                pass.record(Verdict::Success);
                self.ready.push_back(Ok(CompletionChunk::Finished {
                    reason: conclusion.reason,
                    usage: conclusion.usage,
                }));
            }
            Err(failure) => {
                let cost = if self.assembler.cost.is_some() {
                    bill.settle(None, self.assembler.cost)
                } else if self.first_token_ms.is_some() || failure.may_be_billed() {
                    bill.charge_all()
                } else {
                    bill.release()
                };
                settle(entry, cost);
                self.report(&held, StopCause::Failed, None, cost);
                shared.settle(&failure, &permit, pass);
                self.ready.push_back(Err(failure.into_error(scrubber)));
            }
        }
    }

    fn report(
        &self,
        (slot, adapter): &(Option<SlotLease>, Option<AdapterLease>),
        stop: StopCause,
        end: Option<&Conclusion>,
        (cost, cost_source): (NanoUsd, CostSource),
    ) {
        let report = TurnReport {
            step_id: self.ticket.step,
            adapter: adapter.as_ref().map(|adapter| adapter.tag),
            stop,
            usage: end.map(|end| end.usage).unwrap_or_default(),
            usage_estimated: end.is_none_or(|end| end.estimated),
            cost: self.ticket.charged.saturating_add(cost),
            cost_source,
            attempts: self.ticket.attempts,
            first_token_ms: self.first_token_ms,
            total_ms: millis(self.ticket.begun.elapsed()),
            prefix: self.ticket.prefix,
            slot: slot.as_ref().map(|slot| slot.id),
            reasoning_bytes: self.assembler.reasoning_bytes,
        };
        tracing::debug!(step = %report.step_id, stop = ?report.stop, attempts = report.attempts,
            total_ms = report.total_ms, "turn ended");
        let now = self.shared.now_ms();
        self.shared.telemetry(|telemetry| {
            if !report.usage_estimated {
                let (agent, clock) = (self.ticket.agent, self.ticket.kv_clock);
                telemetry.completed(agent, report.usage, clock, now);
            }
            telemetry.report(report);
        });
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        if let Some(lease) = self.lease.take() {
            // The provider may go on generating.
            let cost = lease.bill.settle(None, self.assembler.cost);
            settle(lease.entry, cost);
            self.report(
                &(lease.slot, lease.adapter),
                StopCause::Cancelled,
                None,
                cost,
            );
        }
    }
}
