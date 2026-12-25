//! One model call: build the prompt, read the stream, decide what the agent asked for (spec
//! `08`, sections 2.3 and 3.7).

use std::{
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::Duration,
};

use futures_util::StreamExt;
use localrsi_types::{
    data::{OntologyGraph, QueryFingerprint},
    error::{Classify, DataError, ErrorClass, InferenceError, SqlRejection},
    id::{AgentId, ContentHash, HypothesisId, RunId, StepId},
    inference::{
        ChatMessage, CompletionChunk, CompletionRequest, CompletionStream, PlacementHint,
        PromptGuard, SamplingParams, TokenUsage,
    },
    num::FiniteF64,
    redact::Redacted,
    schema,
    verify::{Claim, FalsifierKind},
};
use tokio::{
    sync::{Notify, oneshot},
    time::{Instant, timeout, timeout_at},
};
use tokio_util::sync::CancellationToken;

use super::{
    action::{self, Action},
    brief::SkepticBrief,
    engine::{Engines, Failed, millis_since},
    pool::Priority,
    prompt::{Prompt, Spoken},
};
use crate::{
    core::{
        arena::{AgentSlot, Archetype},
        event::{ClaimFacts, ControlEvent, Fault, Method, TurnKey, TurnOutcome, TurnResult, Usage},
        note::Note,
        state::RouteHeader,
    },
    search::{blackboard::DiscoveryWitness, island::UNNAMED},
    store::{access::Packed, control::Side},
};

/// No action is longer (FR-034).
const OUTPUT_BYTES: usize = 32 * 1_024;
/// What the agent sees again of an output that was too long.
const SHOWN_BYTES: usize = 1_024;
/// Section 8.3: between two tokens.
const GAP: Duration = Duration::from_secs(10);
/// How long a turn that is over waits until the last copy of its prompt is dropped. Less than the
/// time after which a cancelled turn is given up.
const LAST_COPY: Duration = Duration::from_secs(1);
/// The estimate of the reducer (section 3.4).
const BYTES_PER_TOKEN: u32 = 3;

/// How many answers may be read while their lane works on the next call. With more, the lanes wait
/// for the readers, so there are never many more answers in memory than lanes.
pub(crate) const READERS: usize = 4;

/// What a turn reports before its end.
pub(crate) struct Told<S, E> {
    pub(crate) started: S,
    pub(crate) call_ended: E,
}

/// All that decides what the messages of an agent's next prompt say (CP-20). A grant changes none of
/// it, so they can be made before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Text {
    agent: AgentId,
    archetype: Archetype,
    island: u8,
    head: ContentHash,
    compacted_at: u16,
}

impl Text {
    pub(crate) const fn of(slot: &AgentSlot) -> Self {
        Self {
            agent: slot.agent_id,
            archetype: slot.archetype,
            island: slot.island,
            head: slot.transcript_head,
            compacted_at: slot.compacted_at,
        }
    }
}

/// The messages of a prompt that another task makes. It may fail or be stopped.
pub(crate) type Ahead = oneshot::Receiver<Result<Vec<ChatMessage>, Failed>>;

/// Everything about the agent that a turn needs. Copied from the slot when the turn is released,
/// so the task holds no reference to the state.
#[derive(Debug, Clone)]
pub(crate) struct TurnJob {
    pub(crate) key: TurnKey,
    pub(crate) route: u8,
    pub(crate) step: StepId,
    pub(crate) text: Text,
    prompt_tokens: u32,
    /// Micro-dollars held for this turn.
    reserved: u64,
    temperature_milli: u16,
    top_p_milli: u16,
    prefix: [u64; 4],
    warm: bool,
}

impl TurnJob {
    pub(crate) fn new(key: TurnKey, slot: &AgentSlot) -> Self {
        Self {
            key,
            route: slot.backend,
            step: slot.step_id,
            text: Text::of(slot),
            prompt_tokens: slot.prompt_tokens,
            reserved: slot.reserved_spend,
            temperature_milli: slot.temperature_milli,
            top_p_milli: slot.top_p_milli,
            prefix: slot.prefix,
            warm: slot.has(crate::core::arena::flag::WARM),
        }
    }
}

pub(crate) type Completion = (TurnOutcome, Box<Side>);

/// Runs until the outcome is known. A cancelled call drops its stream, which frees the lane of
/// the server by contract.
///
/// The prompt is put together while the grant is still being written. Nothing leaves this process
/// before `granted` says that it is durable (CP-11). `None` if that will not happen. The messages may
/// be there already, or be made `ahead` (CP-36a).
pub(crate) async fn run(
    engines: &Arc<Engines>,
    job: &TurnJob,
    cancel: &CancellationToken,
    mut granted: oneshot::Receiver<()>,
    mut ahead: Option<Ahead>,
    told: Told<
        impl FnOnce(ControlEvent) + Send + 'static,
        impl FnOnce(ControlEvent) + Send + 'static,
    >,
) -> Option<Completion> {
    let none = |outcome| Some((outcome, Box::default()));
    let Some(served) = engines.served.get(usize::from(job.route)) else {
        return none(TurnOutcome::failed(
            ErrorClass::Permanent,
            Fault::Refused,
            Usage::default(),
        ));
    };
    let key = job.key;
    let Told {
        started,
        call_ended,
    } = told;
    let permit = Permit::new(move || started(ControlEvent::TurnStarted { key }));
    let (whole, first) = served.patience();
    let request = by_grant(&mut granted, || build(engines, job, whole, ahead.take()));
    let request = tokio::select! {
        biased;
        () = cancel.cancelled() => return none(TurnOutcome::cancelled(Usage::default(), 0)),
        request = request => request?,
    };
    let start = Instant::now();
    let request = match request {
        Ok(mut request) => {
            request.guard = PromptGuard::new(permit.guard());
            request
        }
        Err(failed) => {
            return none(TurnOutcome::failed(
                failed.class,
                Fault::Request,
                Usage::default(),
            ));
        }
    };
    let meter = engines.meter.as_ref();
    let before = meter.map(|meter| meter.open_step(job.step).0);
    let mut heard = Heard::default();
    let deadline = start + Duration::from_millis(whole);
    let ended = tokio::select! {
        biased;
        () = cancel.cancelled() => Err(Broken::Cancelled),
        ended = timeout_at(deadline, listen(served, request, Duration::from_millis(first), &mut heard)) =>
            ended.unwrap_or(Err(Broken::Failed(ErrorClass::Transient, Fault::Deadline, 0))),
    };
    permit.end().await;
    let usage = heard.usage(job.prompt_tokens);
    let decode_ms = heard.first.map_or(0, millis_since);
    // The stream is gone by now, and with it the reservation of a turn that broke off.
    let after = meter.map(|meter| meter.step_cost(job.step).0);
    let spend = match (after, before) {
        (Some(after), Some(before)) => after.saturating_sub(before),
        _ => {
            let route = engines.header.routes.get(usize::from(job.route));
            route.map_or(0, |route| heard.spend(route, job.reserved, &ended))
        }
    };
    match ended {
        Err(Broken::Cancelled) => none(TurnOutcome {
            decode_ms,
            ..TurnOutcome::cancelled(usage, spend)
        }),
        Err(Broken::Failed(class, fault, retry_after_ms)) => {
            let result = TurnResult::Error {
                class,
                fault,
                retry_after_ms,
            };
            none(TurnOutcome {
                spend,
                decode_ms,
                result,
                ..TurnOutcome::failed(class, fault, usage)
            })
        }
        Ok(()) => {
            served.took(heard.first_ms, u64::from(millis_since(start)));
            let route = &engines.header.routes[usize::from(job.route)];
            let reader = engines.shared.readers.try_acquire();
            if reader.is_ok() && !route.lane_cache {
                call_ended(ControlEvent::CallEnded {
                    key,
                    usage,
                    decode_ms,
                });
            }
            let (outcome, side) = conclude(engines, job, heard, usage, spend).await;
            let outcome = TurnOutcome {
                decode_ms,
                ..outcome
            };
            Some((outcome, side))
        }
    }
}

/// What `make` reads while the grant is still being written, or right after it. `None` if the grant
/// never becomes durable.
///
/// What is read may be in the same batch as the grant. So a failure counts only if the grant was
/// durable before `make` began: it can become so while `make` fails, and then the reason is gone.
async fn by_grant<T, E, F: Future<Output = Result<T, E>>>(
    granted: &mut oneshot::Receiver<()>,
    mut make: impl FnMut() -> F,
) -> Option<Result<T, E>> {
    let durable = granted.try_recv().is_ok();
    let made = make().await;
    if durable {
        return Some(made);
    }
    granted.await.ok()?;
    Some(match made {
        Err(_) => make().await,
        made => made,
    })
}

/// The permit of the prompt builder, given back when the last copy of the prompt is dropped: the
/// request, the copy that a hybrid route keeps for its fallback, or the body on its way to the
/// server. Only a few prompts exist at a time, and any number of calls can wait for their answer
/// (ARC-20). A timer cannot know that (`11f`, P2-M2).
struct Permit(Arc<Copies>);

type GiveBack = Box<dyn FnOnce() + Send>;

struct Copies {
    give_back: Mutex<Option<GiveBack>>,
    /// The last copy is gone.
    gone: Notify,
}

impl Permit {
    fn new(give_back: impl FnOnce() + Send + 'static) -> Self {
        Self(Arc::new(Copies {
            give_back: Mutex::new(Some(Box::new(give_back))),
            gone: Notify::new(),
        }))
    }

    fn guard(&self) -> Arc<dyn Send + Sync> {
        Arc::new(LastCopy(Arc::clone(&self.0)))
    }

    /// The end of the turn gives the permit back too, so nothing may do it after that. A turn that
    /// is cancelled or breaks off drops its call, but the connection may still have the body for a
    /// moment. The turn has not ended before that is gone too, or there would be one prompt more
    /// than there are permits. A transport that never lets go holds up nothing for ever.
    async fn end(self) {
        let held = self.0.lock().is_some();
        if held && timeout(LAST_COPY, self.0.gone.notified()).await.is_err() {
            tracing::warn!("a backend keeps a prompt after the end of its turn (ARC-20)");
        }
        drop(self.0.lock().take());
    }
}

impl Copies {
    fn lock(&self) -> MutexGuard<'_, Option<GiveBack>> {
        self.give_back
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

struct LastCopy(Arc<Copies>);

impl Drop for LastCopy {
    fn drop(&mut self) {
        // Called under the lock, so that it comes before the end of the turn or not at all.
        let mut permit = self.0.lock();
        if let Some(give_back) = permit.take() {
            give_back();
        }
        drop(permit);
        self.0.gone.notify_one();
    }
}

enum Broken {
    Cancelled,
    Failed(ErrorClass, Fault, u32),
}

/// What has arrived of the stream.
#[derive(Default)]
struct Heard {
    text: String,
    too_long: bool,
    sent: bool,
    /// The first token, and how long after the request it came.
    first: Option<Instant>,
    /// The server took the request.
    taken: bool,
    first_ms: u64,
    usage: Option<TokenUsage>,
}

impl Heard {
    /// Without a report of the server, an estimate.
    fn usage(&self, prompt_tokens: u32) -> Usage {
        match self.usage {
            Some(usage) if usage.prompt_tokens > 0 => Usage {
                prompt: usage.prompt_tokens,
                cached: usage.cached_prompt_tokens.min(usage.prompt_tokens),
                completion: usage.completion_tokens,
            },
            _ if self.sent => Usage {
                prompt: prompt_tokens,
                cached: 0,
                completion: self.text.len() as u32 / BYTES_PER_TOKEN,
            },
            _ => Usage::default(),
        }
    }

    /// Without a meter: the reported tokens at the price of the route. Nobody can say what a turn
    /// cost that broke off, so it costs all that was reserved. A refused request costs nothing.
    fn spend(&self, route: &RouteHeader, reserved: u64, ended: &Result<(), Broken>) -> u64 {
        if let Some(usage) = self.usage.filter(|usage| usage.prompt_tokens > 0) {
            return route.price(usage.prompt_tokens.into(), usage.completion_tokens.into());
        }
        let lost = matches!(
            ended,
            Err(Broken::Cancelled
                | Broken::Failed(_, Fault::Stall | Fault::Deadline | Fault::Stream, _))
        );
        if self.sent && (self.taken || lost) {
            reserved
        } else {
            0
        }
    }

    fn hear(&mut self, text: &str) {
        let room = OUTPUT_BYTES.saturating_sub(self.text.len());
        if text.len() > room {
            self.too_long = true;
        }
        let cut = (0..=text.len().min(room))
            .rev()
            .find(|at| text.is_char_boundary(*at))
            .unwrap_or(0);
        self.text.push_str(&text[..cut]);
    }
}

async fn listen(
    served: &super::engine::Served,
    request: CompletionRequest,
    first: Duration,
    heard: &mut Heard,
) -> Result<(), Broken> {
    let failed = |error: &InferenceError| {
        let (fault, wait) = fault(error);
        Broken::Failed(error.class(), fault, wait)
    };
    let stalled = || Broken::Failed(ErrorClass::Transient, Fault::Stall, 0);
    heard.sent = true;
    let start = Instant::now();
    let answered = timeout(first, served.backend.complete(request)).await;
    let mut stream: CompletionStream = match answered {
        Ok(Ok(stream)) => stream,
        Ok(Err(error)) => return Err(failed(&error)),
        Err(_) => return Err(stalled()),
    };
    heard.taken = true;
    loop {
        // The wait for the first token began with the request.
        let patience = if heard.first.is_none() {
            first.saturating_sub(start.elapsed())
        } else {
            GAP
        };
        let chunk = match timeout(patience, stream.next()).await {
            Err(_) => return Err(stalled()),
            Ok(None) => return Err(Broken::Failed(ErrorClass::Transient, Fault::Stream, 0)),
            Ok(Some(Err(error))) => return Err(failed(&error)),
            Ok(Some(Ok(chunk))) => chunk,
        };
        if heard.first.is_none() {
            heard.first = Some(Instant::now());
            heard.first_ms = u64::from(millis_since(start));
        }
        match chunk {
            CompletionChunk::Text { delta } => heard.hear(delta.get()),
            // Servers with their own tool syntax. The arguments are the action.
            CompletionChunk::ToolCall { arguments_json, .. } => heard.hear(arguments_json.get()),
            CompletionChunk::Tokens { .. } => {}
            CompletionChunk::Finished { usage, .. } => {
                heard.usage = Some(usage);
                return Ok(());
            }
        }
        if heard.too_long {
            // Dropping the stream stops the server.
            return Ok(());
        }
    }
}

/// Section 8.3.
fn fault(error: &InferenceError) -> (Fault, u32) {
    let wait = |ms: &u64| u32::try_from(*ms).unwrap_or(u32::MAX);
    match error {
        InferenceError::Connect(_) => (Fault::Connect, 0),
        InferenceError::Saturated { retry_after_ms } => (Fault::RateLimited, wait(retry_after_ms)),
        InferenceError::Http { status: 429, .. } => (Fault::RateLimited, 0),
        InferenceError::Http { status: 507, .. } => (Fault::OutOfMemory, 0),
        InferenceError::Http { status: 500.., .. } => (Fault::Server, 0),
        InferenceError::Http {
            status: 400 | 401 | 403 | 404,
            ..
        }
        | InferenceError::EgressDenied { .. }
        | InferenceError::Unsupported { .. }
        | InferenceError::NotImplemented(_) => (Fault::Refused, 0),
        InferenceError::Http { .. }
        | InferenceError::ContextOverflow { .. }
        | InferenceError::Adapter { .. } => (Fault::Request, 0),
        InferenceError::Protocol { .. } => (Fault::Stream, 0),
        InferenceError::Deadline => (Fault::Deadline, 0),
    }
}

async fn build(
    engines: &Arc<Engines>,
    job: &TurnJob,
    deadline_ms: u64,
    ahead: Option<Ahead>,
) -> Result<CompletionRequest, Failed> {
    // Whatever went wrong ahead of time, for example because the last message was not written yet,
    // says nothing about this turn.
    let made = match ahead {
        Some(ahead) => ahead.await.ok().and_then(Result::ok),
        None => None,
    };
    let messages = match made {
        Some(messages) => messages,
        None => messages(engines, job.text).await?,
    };
    let served = &engines.served[usize::from(job.route)];
    let model = served.backend.descriptor();
    let max_tokens = engines.header.routes[usize::from(job.route)].max_output;
    let number = |milli: u16| {
        FiniteF64::new(f64::from(milli) / 1_000.0)
            .map_err(|_| Failed::new(ErrorClass::Permanent, Default::default()))
    };
    let sampling = SamplingParams {
        temperature: number(job.temperature_milli)?,
        top_p: number(job.top_p_milli)?,
        max_tokens,
        stop: Vec::new(),
        seed: Some(
            job.step
                .0
                .iter()
                .take(8)
                .fold(0, |seed, byte| seed << 8 | u64::from(*byte)),
        ),
    };
    Ok(CompletionRequest {
        schema_version: schema::COMPLETION_REQUEST,
        step_id: job.step,
        model: model.backend_model.clone(),
        messages,
        sampling,
        json_schema: model
            .capabilities
            .constrained_json
            .then(|| action::json_schema(job.text.archetype)),
        token_logprobs: false,
        adapter: served.adapter.clone(),
        deadline_ms,
        hint: Some(PlacementHint {
            affinity: job.text.agent,
            prefix: job.prefix,
            warm: job.warm,
        }),
        guard: PromptGuard::default(),
    })
}

/// Reads the transcript of an agent and puts the messages of its next prompt together.
pub(crate) async fn messages(
    engines: &Arc<Engines>,
    text: Text,
) -> Result<Vec<ChatMessage>, Failed> {
    let Text {
        agent,
        archetype,
        island,
        head,
        compacted_at,
    } = text;
    let blobs = engines
        .hydrate(agent, head)
        .await
        .map_err(|error| Failed::from(&error))?;
    let brief = match (archetype, blobs.first()) {
        (Archetype::Skeptic, Some(first)) => Some(brief(engines, first).await?),
        _ => None,
    };
    let shared = Arc::clone(engines);
    let priority = if archetype == Archetype::Skeptic {
        Priority::Skeptic
    } else {
        Priority::Usual
    };
    engines
        .compute(priority, move || {
            let prompt = Prompt {
                levels: &shared.levels,
                space: &shared.header.space,
                nonce_key: shared.header.nonce_key,
                agent,
                archetype,
                island,
                compacted_at,
                brief,
            };
            prompt.render(&blobs, &*shared.redactor)
        })
        .await?
        .map_err(|error| Failed::from(&error))
}

/// The text of a Skeptic's first message, made of typed fields of the store (section 6.2). The
/// words of the Scout are read here and not passed on: `SkepticBrief` has no input for them.
async fn brief(engines: &Arc<Engines>, first: &Packed) -> Result<String, Failed> {
    let stored = |error| Failed::from(&error);
    let bytes = first.unpack().map_err(stored)?;
    let Ok(Note::Brief { hypothesis, focus }) = serde_json::from_slice(&bytes) else {
        return Err(Failed::new(ErrorClass::Permanent, Default::default()));
    };
    let claim = engines.store.claim(hypothesis).await.map_err(stored)?;
    let (result, _, report) = engines.store.evidence(hypothesis).await.map_err(stored)?;
    let request = engines.request(&claim.measurement.sql);
    let fingerprint = engines
        .discovery
        .fingerprint(&request)
        .await
        .map_err(|error| Failed::from(&error))?;
    let brief = SkepticBrief::new(
        &DiscoveryWitness::lent_by_search(engines),
        &claim.lineage,
        &claim.test,
        claim.direction,
        &claim.min_effect,
        &fingerprint,
        claim.measurement.transform.as_ref(),
        &result,
        &report,
        engines.discovery.schema(),
        engines.discovery.ontology(),
        focus.map(|index| FalsifierKind::ALL[usize::from(index) % FalsifierKind::ALL.len()]),
    );
    let text = brief.and_then(|brief| brief.render());
    text.map_err(|_| Failed::new(ErrorClass::Permanent, Default::default()))
}

/// Reads the action, and for a claim the identity of what it measures.
async fn conclude(
    engines: &Arc<Engines>,
    job: &TurnJob,
    heard: Heard,
    usage: Usage,
    spend: u64,
) -> Completion {
    let (result, claim) = if heard.too_long {
        (
            TurnResult::Invalid {
                security: false,
                cause: None,
            },
            None,
        )
    } else {
        decide(engines, job, &heard.text).await
    };
    let mut text = heard.text;
    if heard.too_long {
        text.truncate(
            (0..=SHOWN_BYTES)
                .rev()
                .find(|at| text.is_char_boundary(*at))
                .unwrap_or(0),
        );
        text.push_str("...");
    }
    let shared = Arc::clone(engines);
    let packed = engines
        .compute(Priority::Usual, move || {
            Spoken::Assistant {
                text: Redacted::text(&*shared.redactor, &text).into_inner(),
            }
            .pack()
        })
        .await;
    let Ok(Ok(blob)) = packed else {
        let failed = TurnOutcome::failed(ErrorClass::Permanent, Fault::Request, usage);
        return (TurnOutcome { spend, ..failed }, Box::default());
    };
    engines.keep_warm(&blob);
    let outcome = TurnOutcome {
        usage,
        spend,
        output: blob.hash,
        output_bytes: blob.raw_bytes as u32,
        decode_ms: 0,
        result,
    };
    (
        outcome,
        Box::new(Side {
            blobs: vec![blob],
            claim,
            ..Side::default()
        }),
    )
}

async fn decide(engines: &Arc<Engines>, job: &TurnJob, text: &str) -> (TurnResult, Option<Claim>) {
    let invalid = |cause, security| (TurnResult::Invalid { security, cause }, None);
    let seed = engines.header.seed;
    let schema = engines.discovery.schema();
    match action::parse(text, job.text.archetype, seed, schema, &*engines.redactor) {
        Err(refused) => {
            // Names are the model's own words, so they are redacted like all of its text.
            let reason = Redacted::text(&*engines.redactor, &refused.to_string());
            tracing::info!(agent = %job.text.agent, %reason, "an action was refused");
            invalid(refused.cause(), false)
        }
        Ok(Action::Query { .. }) => (TurnResult::Query, None),
        Ok(Action::Transform { .. }) => (TurnResult::Transform, None),
        Ok(Action::Answer) => (TurnResult::Answer, None),
        Ok(Action::Check(spec)) => {
            let falsifier = FalsifierKind::ALL
                .iter()
                .position(|kind| *kind == spec.falsifier)
                .unwrap_or(0) as u8;
            (TurnResult::Check { falsifier }, None)
        }
        Ok(Action::Claim(mut claim)) => {
            pin_lineage(engines.discovery.ontology(), &mut claim);
            let request = engines.request(&claim.measurement.sql);
            let fingerprint = match engines.discovery.fingerprint(&request).await {
                Ok(fingerprint) => fingerprint,
                Err(DataError::Guard(error)) => {
                    tracing::info!(agent = %job.text.agent, code = ?error.code, "the SQL of a claim was refused");
                    return invalid(Some(error.code), error.class() == ErrorClass::Security);
                }
                Err(error) => {
                    // The source is at fault and not the model, so the same prompt may be tried again.
                    return (
                        TurnResult::Error {
                            class: error.class(),
                            fault: Fault::Request,
                            retry_after_ms: 0,
                        },
                        None,
                    );
                }
            };
            if let Err(result) = roles(engines, &claim, &fingerprint).await {
                tracing::info!(agent = %job.text.agent, "a claim was refused: its lineage does not match the roles of its SQL");
                return (result, None);
            }
            match facts(engines, &claim, &fingerprint) {
                Some(facts) => (TurnResult::Claim(facts), Some(*claim)),
                None => {
                    let (entity, measure) = (&claim.lineage.entity, &claim.lineage.measure);
                    tracing::info!(agent = %job.text.agent, %entity, %measure, "a claim was refused: the run does not search this table or measure");
                    invalid(Some(SqlRejection::UnknownColumn), false)
                }
            }
        }
    }
}

/// P2-C1: the event time comes from the ontology, never from the claim, so FB-1 applies whenever
/// the table has one. A claim that names no entity key gets the ontology's.
fn pin_lineage(ontology: &OntologyGraph, claim: &mut Claim) {
    let lineage = &mut claim.lineage;
    let mut entities = ontology
        .entities
        .iter()
        .filter(|entity| entity.table == lineage.entity);
    let Some(entity) = entities.next() else {
        return;
    };
    if let Some(time) = std::iter::once(entity)
        .chain(entities)
        .find_map(|entity| entity.event_time.as_ref())
    {
        lineage.event_time = Some(time.clone());
    }
    if lineage.entity_key.is_empty() && !entity.key.is_empty() {
        lineage.entity_key = entity.key.clone();
    }
}

/// P2-C1, P2-H2: the lineage must agree with the roles that the sealed SQL gives each column, and
/// the SQL may not select on the rows it runs on. Refused before the claim is registered.
async fn roles(
    engines: &Arc<Engines>,
    claim: &Claim,
    fingerprint: &QueryFingerprint,
) -> Result<(), TurnResult> {
    let (shared, claim, fingerprint) = (Arc::clone(engines), claim.clone(), fingerprint.clone());
    let checked = engines
        .compute(Priority::Usual, move || {
            let (schema, ontology) = (shared.discovery.schema(), shared.discovery.ontology());
            let verifier = &shared.verifier;
            verifier.check_roles(&claim, &fingerprint, schema, ontology)
        })
        .await;
    match checked {
        Ok(Ok(())) => Ok(()),
        Ok(Err(_)) => Err(TurnResult::Invalid {
            security: false,
            cause: None,
        }),
        Err(failed) => Err(TurnResult::Error {
            class: failed.class,
            fault: Fault::Request,
            retry_after_ms: 0,
        }),
    }
}

/// `None` if a name is not in the run's name table.
fn facts(engines: &Engines, claim: &Claim, fingerprint: &QueryFingerprint) -> Option<ClaimFacts> {
    let space = &engines.header.space;
    let known = |name: &str| Some(space.intern(name)).filter(|index| *index != UNNAMED);
    let method = Method::of(&claim.test);
    let transform = claim.measurement.transform.is_some();
    Some(ClaimFacts {
        hypothesis: hypothesis_id(engines.header.run_id, fingerprint.sealed_hash, claim)?,
        claim_hash: claim_hash(claim)?,
        sketch: fingerprint.sketch,
        coarse: coarse(fingerprint, claim, method),
        entity: known(&claim.lineage.entity.to_string())?,
        measure: known(&claim.lineage.measure)
            // `table.column`, as a claim writes a measure of another table.
            .or_else(|| known(claim.lineage.measure.rsplit('.').next()?))?,
        method,
        direction: claim.direction,
        complexity: fingerprint
            .complexity
            .saturating_add(if transform { 2 } else { 0 }),
        transform,
    })
}

pub(crate) fn claim_hash(claim: &Claim) -> Option<ContentHash> {
    ContentHash::of_json("localrsi.claim.v1", claim).ok()
}

/// `03`, `HypothesisId`: two claims with the same measurement, test, direction and lineage are one
/// hypothesis, whatever their words say (MT-01). The lineage is part of it (P2-C1): the falsifiers
/// read it, so one SQL text under two lineages is two hypotheses, and both count in `M`.
pub(crate) fn hypothesis_id(
    run: RunId,
    sealed: ContentHash,
    claim: &Claim,
) -> Option<HypothesisId> {
    // Canonical: the order in which a claim lists its features or key columns does not matter.
    let mut lineage = claim.lineage.clone();
    lineage.features.sort_unstable();
    lineage.features.dedup();
    lineage.entity_key.sort_unstable();
    lineage.entity_key.dedup();
    let parts = [
        ContentHash::of_json("localrsi.transform_spec.v1", &claim.measurement.transform).ok()?,
        ContentHash::of_json("localrsi.sample_shape.v1", &claim.measurement.shape).ok()?,
        ContentHash::of_json("localrsi.stat_test.v1", &claim.test).ok()?,
        ContentHash::of_json("localrsi.direction.v1", &claim.direction).ok()?,
        ContentHash::of_json("localrsi.lineage.v1", &lineage).ok()?,
    ];
    Some(HypothesisId::derive(&[
        &run.0,
        &sealed.0,
        &parts[0].0,
        &parts[1].0,
        &parts[2].0,
        &parts[3].0,
        &parts[4].0,
    ]))
}

/// What near duplicates have in common, apart from their literals (section 4.3).
fn coarse(fingerprint: &QueryFingerprint, claim: &Claim, method: Method) -> u32 {
    let tables: Vec<String> = fingerprint.tables.iter().map(ToString::to_string).collect();
    let mut parts: Vec<&[u8]> = tables.iter().map(String::as_bytes).collect();
    let (shape, grouping) = (
        fingerprint.predicate_shape.to_le_bytes(),
        fingerprint.grouping.to_le_bytes(),
    );
    let family = [method.family()];
    parts.extend([claim.lineage.measure.as_bytes(), &shape, &grouping, &family]);
    let hash = ContentHash::of_parts("localrsi.coarse.v1", &parts).0;
    u32::from_le_bytes([hash[0], hash[1], hash[2], hash[3]])
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;

    /// The grant becomes durable while the prompt fails, because its last message is in that batch.
    /// The agent used to end as failed, for a message that was there by then.
    #[tokio::test]
    async fn cp_11_a_failure_before_the_grant_is_not_the_last_word() {
        let made = AtomicU32::new(0);
        // What the first and what the later ones find, and when the grant comes.
        let run = async |first: Result<u32, ()>, later: Result<u32, ()>, comes: Option<u32>| {
            let (go, mut granted) = oneshot::channel();
            let go = Mutex::new(Some(go));
            let send = || {
                if let Some(go) = go.lock().unwrap().take() {
                    go.send(()).unwrap();
                }
            };
            made.store(0, Ordering::SeqCst);
            if comes == Some(0) {
                send();
            }
            let made = by_grant(&mut granted, async || {
                let n = made.fetch_add(1, Ordering::SeqCst);
                match comes {
                    Some(1) => send(),
                    None => drop(go.lock().unwrap().take()),
                    _ => {}
                }
                if n == 0 { first } else { later }
            });
            made.await
        };
        let times = || made.load(Ordering::SeqCst);
        assert_eq!(
            (run(Err(()), Ok(7), Some(1)).await, times()),
            (Some(Ok(7)), 2)
        );
        assert_eq!(
            (run(Err(()), Err(()), Some(1)).await, times()),
            (Some(Err(())), 2)
        );
        assert_eq!(
            (run(Ok(3), Ok(7), Some(1)).await, times()),
            (Some(Ok(3)), 1)
        );
        // After the grant everything is there, so a failure is one.
        assert_eq!(
            (run(Err(()), Ok(7), Some(0)).await, times()),
            (Some(Err(())), 1)
        );
        assert_eq!((run(Ok(3), Ok(7), None).await, times()), (None, 1));
    }

    /// `11f`, P2-M2: a cancelled turn whose transport still has the body gives its permit back once,
    /// and not before the body is gone, unless that takes for ever.
    #[tokio::test(start_paused = true)]
    async fn arc_20_a_turn_has_not_ended_while_its_prompt_is_kept() {
        // How long the transport has the body, how long the end of the turn takes, and how many
        // permits the drop of the last copy gives back.
        for (keeps_ms, ends_ms, told) in [(0, 0, 1), (400, 400, 1), (5_000, 1_000, 0)] {
            let back = Arc::new(AtomicU32::new(0));
            let count = Arc::clone(&back);
            let permit = Permit::new(move || {
                count.fetch_add(1, Ordering::SeqCst);
            });
            let call = PromptGuard::new(permit.guard());
            let transport = call.clone();
            // The end of a cancelled call.
            drop(call);
            assert_eq!(back.load(Ordering::SeqCst), 0, "one copy is left");
            let start = Instant::now();
            let kept = tokio::spawn(async move {
                if keeps_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(keeps_ms)).await;
                }
                drop(transport);
            });
            permit.end().await;
            let waited = start.elapsed().as_millis() as u64;
            assert!((ends_ms..ends_ms + 10).contains(&waited), "{waited}");
            assert_eq!(back.load(Ordering::SeqCst), told);
            // Later than the end, nothing is given back a second time.
            kept.await.unwrap();
            assert_eq!(back.load(Ordering::SeqCst), told);
        }
    }

    /// Audit H-4: what a turn cost when no meter counts it.
    #[test]
    fn h4_a_turn_that_broke_off_costs_its_reservation() {
        let mut route = crate::core::state::tests::header(1, 8, 2, 6, 4).routes[0].clone();
        (route.price_prompt, route.price_completion) = (1_000_000, 10_000_000);
        let heard = |taken, usage| Heard {
            text: "a visible text of thirty bytes".to_owned(),
            sent: true,
            taken,
            usage,
            ..Heard::default()
        };
        let failed = |fault| Err(Broken::Failed(ErrorClass::Transient, fault, 0));
        let cost = |heard: &Heard, ended| heard.spend(&route, 900, &ended);

        let reported = TokenUsage {
            prompt_tokens: 100,
            cached_prompt_tokens: 0,
            completion_tokens: 5,
        };
        assert_eq!(cost(&heard(true, Some(reported)), Ok(())), 150);
        // Cut, stalled, cancelled, or finished without a report: nobody knows, so all of it.
        for ended in [
            Ok(()),
            Err(Broken::Cancelled),
            failed(Fault::Stream),
            failed(Fault::Server),
        ] {
            assert_eq!(cost(&heard(true, None), ended), 900);
        }
        // No answer came, and the server may still be at it.
        for fault in [Fault::Stall, Fault::Deadline] {
            assert_eq!(cost(&heard(false, None), failed(fault)), 900);
        }
        for fault in [
            Fault::Connect,
            Fault::RateLimited,
            Fault::Refused,
            Fault::Request,
        ] {
            assert_eq!(cost(&heard(false, None), failed(fault)), 0);
        }
        assert_eq!(cost(&Heard::default(), Err(Broken::Cancelled)), 0);
    }
}
