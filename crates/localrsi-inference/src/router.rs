//! [`InferenceBackend`] over one OpenAI-compatible server.

use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use bytes::Bytes;
use localrsi_types::{
    error::InferenceError,
    id::{AgentId, ContentHash},
    inference::{
        BackendKind, CompletionRequest, CompletionStream, EgressClass, InferenceBackend,
        LoraAdapterRef, ModelDescriptor, PromptGuard,
    },
};
use serde_json::json;
use tokio::time::{Instant, sleep, sleep_until, timeout_at};

use crate::{
    AdapterStatus, CircuitOpen, CircuitState, ConnectOptions, KvTelemetry, StopCause, TurnReport,
    adapter::{Handle, Registry, served_name, verify},
    affinity::{SlotTable, prefix_of},
    assemble::Assembler,
    budget::{Billing, BudgetExhausted, CostSource, DollarBudgetGovernor, NanoUsd},
    capability::{self, LlamaAdapter, Logprobs, llama_adapters},
    config::RouterConfig,
    connection::Connection,
    endpoint::{Endpoint, is_ollama_cloud_model, is_remote_model},
    failure::{Failure, millis},
    providers::{Provider, ProviderConfig, ProviderPreset},
    retry,
    scrub::Scrubber,
    sse,
    transport::HttpResponse,
    turn::{Lease, Mode, Shared, Ticket, Turn},
    wire::{Dialect, Target, chat_body},
};

/// Hard cap of `TierPlan::slots`.
const SLOTS_MAX: u32 = 128;
/// Context for which slots are planned (PRD section 3.4).
const PLANNED_CONTEXT: u32 = 8192;
/// Keeps `Instant` arithmetic in range.
const DEADLINE_MAX: Duration = Duration::from_secs(7 * 24 * 3600);

/// The backend that `connect` returns, with its telemetry.
pub struct Router {
    descriptor: ModelDescriptor,
    dialect: Dialect,
    logprobs: Logprobs,
    shared: Arc<Shared>,
    adapters: Arc<Registry>,
    billing: Billing,
    /// Fixed when `llama-server` starts.
    llama: Vec<LlamaAdapter>,
}

fn unsupported(capability: impl Into<String>) -> InferenceError {
    InferenceError::Unsupported {
        capability: capability.into(),
    }
}

/// Slots that fit when the cache turns out to be fp16 although 4-bit was planned (FR-036). Both
/// per-slot sizes are those of PRD section 3.1.
fn fp16_slots(planned: u32, model: &ModelDescriptor) -> u32 {
    let shape = &model.footprint;
    let context = u64::from(PLANNED_CONTEXT.min(model.context_tokens));
    let window = context.min(shape.window_tokens.into());
    let kv = shape
        .kv_full_bytes_per_token
        .saturating_mul(context)
        .saturating_add(shape.kv_window_bytes_per_token.saturating_mul(window));
    let fp16 = kv.saturating_add(shape.fixed_bytes_per_slot);
    // 4.5 of 16 bits.
    let four_bit = (kv / 32 * 9).saturating_add(shape.fixed_bytes_per_slot);
    let slots = u128::from(planned) * u128::from(four_bit) / u128::from(fp16.max(1));
    u32::try_from(slots).unwrap_or(planned).clamp(1, planned)
}

/// The serialized prompt. It has the guard of its request, because the network may hold it longer
/// than the router does.
pub(crate) struct Prompt {
    body: Vec<u8>,
    _guard: PromptGuard,
}

impl Prompt {
    pub(crate) const fn new(body: Vec<u8>, guard: PromptGuard) -> Self {
        Self {
            body,
            _guard: guard,
        }
    }
}

impl AsRef<[u8]> for Prompt {
    fn as_ref(&self) -> &[u8] {
        &self.body
    }
}

/// The body of a turn, kept for a retry until a fixed time after it was first sent (ARC-20). The time
/// goes on while a server does not answer, while the turn waits for its next try and while it waits
/// for a slot. When it is over, the body is dropped, and the caller decides about another try: the
/// swarm has a backoff that needs no prompt in memory (`11f`, P2-M2).
struct Kept {
    body: Option<Bytes>,
    until: Option<Instant>,
}

impl Kept {
    /// `None` before the body was sent, when no time runs yet.
    fn until(&self, deadline: Instant) -> Instant {
        self.until.map_or(deadline, |until| until.min(deadline))
    }

    fn is_over(&self) -> bool {
        self.until.is_some_and(|until| Instant::now() >= until)
    }

    /// Waits for `work`, and drops the body if its time is over before that.
    async fn during<T>(&mut self, work: impl Future<Output = T>) -> T {
        let mut work = std::pin::pin!(work);
        if let (Some(until), true) = (self.until, self.body.is_some()) {
            tokio::select! {
                biased;
                done = &mut work => return done,
                () = sleep_until(until) => self.body = None,
            }
        }
        work.await
    }
}

impl Router {
    /// Checks egress, pins the address and runs the capability test.
    pub async fn connect(
        mut model: ModelDescriptor,
        options: ConnectOptions,
        config: RouterConfig,
    ) -> Result<Self, InferenceError> {
        if matches!(
            model.backend,
            BackendKind::Embedded | BackendKind::Fake | BackendKind::Replay
        ) {
            return Err(unsupported("this backend kind over HTTP"));
        }
        let url = model
            .endpoint
            .as_deref()
            .ok_or_else(|| unsupported("a model without an endpoint"))?;
        let provider = config.provider.clone().unwrap_or_else(|| {
            ProviderConfig::new(ProviderPreset::detect(url).unwrap_or(ProviderPreset::Local))
        });
        if provider.preset.is_cloud() {
            // Whatever the descriptor says, this needs consent, and no test may cost money.
            model.backend = BackendKind::RemoteApi;
        }
        let endpoint = Endpoint::open(url, model.backend, options.egress).await?;
        // Known only after the server is known to be Ollama, but no prompt may leave before.
        let hosted =
            |name: &str| model.backend != BackendKind::RemoteApi && is_ollama_cloud_model(name);
        if hosted(&model.backend_model) && options.egress < EgressClass::Transcripts {
            return Err(InferenceError::EgressDenied {
                needed: EgressClass::Transcripts,
                allowed: options.egress,
            });
        }
        if let (Some(name), None) = (provider.preset.api_key_env(), &options.api_key) {
            return Err(unsupported(format!("this provider without a key ({name})")));
        }
        let remote = is_remote_model(&model) || !endpoint.is_loopback();
        let billing = Billing::new(&config.cost, provider.preset, &model, remote)?;
        // Whoever plans with this model has to plan with the price it is billed at.
        model.price = billing.pricing.token_price();
        let provider = Provider::new(&provider, &billing)?;
        let scrubber = Arc::new(Scrubber {
            redactor: options.redactor,
            key: options.api_key,
        });
        let mut connection = Connection::new(
            endpoint,
            scrubber.clone(),
            provider,
            model.context_tokens,
            config.timeouts.connect,
            config.timeouts.control,
        )?;
        let fail = |failure: Failure| failure.into_error(&scrubber);
        let measured = tokio::select! {
            biased;
            () = config.shutdown.cancelled() => Err(Failure::Shutdown),
            measured = capability::measure(&connection, &model, &config, billing.is_billable()) => measured,
        }
        .map_err(fail)?;
        let llama = match measured.dialect {
            Dialect::LlamaCpp => llama_adapters(&connection).await.map_err(fail)?,
            _ => Vec::new(),
        };

        let mut slots = options.max_slots.clamp(1, SLOTS_MAX);
        if let Some(server) = measured.slots {
            // This memory is in use already, whatever its type.
            slots = slots.min(server.max(1));
        } else if model.capabilities.kv_4bit && !measured.capabilities.kv_4bit {
            slots = fp16_slots(slots, &model);
        }
        if !measured.capabilities.batching {
            slots = 1;
        }
        if let Some(kind) = measured.dialect.kind()
            && kind != model.backend
            && model.backend != BackendKind::ClusterShard
        {
            tracing::warn!(expected = ?model.backend, found = ?kind, "the endpoint is another server");
            model.backend = kind;
        }
        model.backend_model = measured.model;
        model.capabilities = measured.capabilities;
        if let Some(served) = measured.context_tokens {
            model.context_tokens = model.context_tokens.min(served);
        }
        connection.context_tokens = model.context_tokens;
        tracing::info!(model = %model.id, server = ?measured.dialect, slots,
            capabilities = ?model.capabilities, "connected");
        let table = measured.slots.map(SlotTable::new);
        Ok(Self {
            dialect: measured.dialect,
            logprobs: measured.logprobs,
            shared: Shared::new(connection, config, slots, table),
            adapters: Arc::default(),
            billing,
            llama,
            descriptor: model,
        })
    }

    #[must_use]
    pub fn dialect(&self) -> Dialect {
        self.dialect
    }

    #[must_use]
    pub fn circuit(&self) -> CircuitState {
        self.shared.breaker.state()
    }

    /// The dollars of this router and of all others that share its governor.
    #[must_use]
    pub fn governor(&self) -> &Arc<DollarBudgetGovernor> {
        &self.billing.governor
    }

    /// Requests that hold a slot now.
    #[must_use]
    pub fn active(&self) -> u32 {
        self.shared.admission.active()
    }

    #[must_use]
    pub fn kv_telemetry(&self) -> KvTelemetry {
        self.shared.telemetry(|telemetry| telemetry.kv())
    }

    /// How long the prefix of `agent` should still be cached (`08`, section 3.3). 0 is "cold".
    #[must_use]
    pub fn residency_ms(&self, agent: AgentId) -> u64 {
        if !self.descriptor.capabilities.prefix_cache {
            return 0;
        }
        let now = self.shared.now_ms();
        self.shared
            .telemetry(|telemetry| telemetry.residency_ms(agent, now))
    }

    /// The last 64 turns, oldest first.
    #[must_use]
    pub fn recent_turns(&self) -> Vec<TurnReport> {
        self.shared.telemetry(|telemetry| telemetry.turns())
    }

    #[must_use]
    pub fn adapters(&self) -> Vec<AdapterStatus> {
        self.adapters.status()
    }

    async fn check_health(&self) -> Result<(), Failure> {
        let path = match self.dialect {
            Dialect::Ollama => "/api/version",
            Dialect::Generic | Dialect::MuseInference => "/v1/models",
            _ => "/health",
        };
        let reply = self.shared.connection.get(path).await?;
        let alive = reply.status == 200
            // An API without a model list still answered.
            || (self.dialect == Dialect::Generic && matches!(reply.status, 404 | 405));
        if alive {
            Ok(())
        } else {
            Err(self.shared.connection.refusal(&reply))
        }
    }

    fn is_mine(&self, model: &str) -> bool {
        model == self.descriptor.id || model == self.descriptor.backend_model
    }

    /// Routers in front of several vLLM or SGLang replicas can hash on these. The servers ignore
    /// them. Both are hashes, and neither is sent to a remote API.
    fn affinity_headers(
        &self,
        agent: Option<AgentId>,
        prefix: [u64; 4],
    ) -> Vec<(&'static str, String)> {
        if !matches!(self.dialect, Dialect::Vllm | Dialect::Sglang) {
            return Vec::new();
        }
        let mut headers = vec![("X-Localrsi-Prefix", format!("{:016x}", prefix[1]))];
        if let Some(agent) = agent {
            headers.push(("X-Session-Id", agent.to_string()));
        }
        headers
    }

    /// Sends the body. Keeps a copy only if there can be another try, and only as long as the policy
    /// says since the first one (ARC-20).
    async fn dispatch(
        &self,
        kept: &mut Kept,
        attempt: u32,
        headers: Vec<(&'static str, String)>,
    ) -> Result<HttpResponse, Failure> {
        let retry = &self.shared.config.retry;
        kept.until
            .get_or_insert_with(|| Instant::now() + retry.effective_keep_body());
        let bytes = if attempt < retry.attempts {
            kept.body.clone()
        } else {
            kept.body.take()
        };
        let send = self
            .shared
            .connection
            .chat(bytes.unwrap_or_default(), headers);
        kept.during(send).await
    }

    async fn start(&self, request: CompletionRequest) -> Result<Turn, Failure> {
        let shared = &self.shared;
        let config = &shared.config;
        let begun = Instant::now();
        let deadline = begun + Duration::from_millis(request.deadline_ms).min(DEADLINE_MAX);
        let late = |_| Failure::Deadline;
        let step = request.step_id;
        let redactor = shared.connection.scrubber.redactor.as_ref();
        let broke = |reason: BudgetExhausted| Failure::Refused(reason.into_error(redactor));
        let most = self.billing.upper_bound(&request);
        self.billing.governor.check(most).map_err(broke)?;
        // Between two tries nothing is in flight, and what the first one cost must stay known.
        let _open = self.billing.governor.hold_step(step);
        // Slot first: a waiting request must not hold a second copy of its prompt.
        let permit = timeout_at(deadline, shared.admission.acquire(step));
        let mut permit = Some(permit.await.map_err(late)?);

        let adapter = match &request.adapter {
            // Version 0 is the base model by contract.
            Some(adapter) if adapter.version > 0 => {
                Some(self.adapters.lease(adapter).map_err(|reason| {
                    Failure::Refused(InferenceError::Adapter {
                        adapter: adapter.adapter_hash,
                        reason,
                    })
                })?)
            }
            _ => None,
        };
        let agent = request.hint.map(|hint| hint.affinity);
        let tag = adapter.as_ref().map(|adapter| adapter.tag.0);
        let prefix = request.hint.map_or_else(
            || prefix_of(&self.descriptor.backend_model, tag, &request.messages),
            |hint| hint.prefix,
        );
        let mut slot = shared
            .slots
            .as_ref()
            .and_then(|slots| slots.take(agent, prefix));
        let stream = !(request.token_logprobs && self.logprobs == Logprobs::Whole);
        let llama: Vec<u32> = self.llama.iter().map(|adapter| adapter.id).collect();
        let target = Target {
            dialect: self.dialect,
            model: &self.descriptor.backend_model,
            capabilities: self.descriptor.capabilities,
            stream,
            slot: slot.as_ref().map(|slot| slot.id),
            adapter: adapter.as_ref().map(|adapter| &*adapter.handle),
            llama_adapters: &llama,
            provider: &shared.connection.provider,
        };
        let body = chat_body(&request, &target).map_err(Failure::Refused)?;
        let (max_tokens, trace) = (request.sampling.max_tokens, request.token_logprobs);
        let prompt_bytes: usize = request.messages.iter().map(|m| m.content.get().len()).sum();
        let guard = request.guard.clone();
        drop(request);
        let mut kept = Kept {
            body: Some(Bytes::from_owner(Prompt::new(body, guard))),
            until: None,
        };
        let headers = self.affinity_headers(agent, prefix);

        let mut attempts = 0;
        let mut charged = NanoUsd::ZERO;
        // Why there is another try, and what the caller hears if there is no time for it.
        let mut last: Option<(Failure, CostSource)> = None;
        loop {
            // No turn waits for a slot with a prompt that it may not send any more.
            let limit = kept.until(deadline);
            let given = |last: Option<(Failure, CostSource)>, charged| match last {
                Some((failure, source)) if Instant::now() < deadline => {
                    self.report_failure(step, tag, prefix, attempts, begun, (charged, source));
                    failure
                }
                _ => Failure::Deadline,
            };
            let held = match permit.take() {
                Some(permit) => permit,
                None => match timeout_at(limit, shared.admission.acquire(step)).await {
                    Ok(permit) => permit,
                    Err(_) => return Err(given(last, charged)),
                },
            };
            let pass = shared.breaker.admit().map_err(|wait| {
                Failure::CircuitOpen(CircuitOpen {
                    retry_after_ms: millis(wait),
                })
            })?;
            if pass.trial {
                let health = kept.during(timeout_at(deadline, self.check_health())).await;
                if let Err(failure) = health.unwrap_or(Err(Failure::Deadline)) {
                    shared.settle(&failure, &held, pass);
                    return Err(failure);
                }
            }
            // Last, so that no failure above holds or costs anything.
            let mut bill = self.billing.reserve(step, most).map_err(broke)?;
            // `11f`, H-4: this try is on disk before a byte of it leaves.
            let record = timeout_at(deadline, self.billing.record(step, most));
            let recorded = kept.during(record).await;
            let entry = match recorded {
                Ok(Ok(entry)) => entry,
                failed => {
                    let failure = match failed {
                        Ok(Err(error)) => Failure::Refused(error),
                        _ => Failure::Deadline,
                    };
                    shared.settle(&failure, &held, pass);
                    return Err(failure);
                }
            };
            if kept.is_over() {
                // Nothing was sent: no cost, no verdict, and the slot is free.
                drop((kept, bill, pass, held));
                if let Some(entry) = entry {
                    entry.settle(NanoUsd::ZERO).await;
                }
                return Err(given(last, charged));
            }
            bill.sent();
            attempts += 1;
            let kv_clock = shared.telemetry(|telemetry| telemetry.kv_clock());
            let first_token = if stream {
                shared.telemetry(|t| t.first_token_limit(config.timeouts.first_token))
            } else {
                DEADLINE_MAX
            };
            let first_token_at = Instant::now() + first_token;
            let response = timeout_at(
                first_token_at.min(deadline),
                self.dispatch(&mut kept, attempts, headers.clone()),
            )
            .await
            .unwrap_or_else(|_| {
                Err(if first_token_at < deadline {
                    Failure::Stalled {
                        waiting_for: "first token",
                        limit: first_token,
                    }
                } else {
                    Failure::Deadline
                })
            });
            let failure = match response {
                Ok(response) => {
                    // A server may ignore `stream`.
                    let json = response
                        .headers
                        .get("content-type")
                        .is_some_and(|kind| kind.starts_with("application/json"));
                    let mode = if json || !stream {
                        Mode::Whole(Vec::new())
                    } else {
                        Mode::Events(sse::Parser::default())
                    };
                    let ticket = Ticket {
                        step,
                        agent,
                        prefix,
                        begun,
                        deadline,
                        attempts,
                        kv_clock,
                        max_tokens,
                        charged,
                    };
                    let lease = Lease {
                        permit: held,
                        pass,
                        slot: slot.take(),
                        adapter,
                        bill,
                        entry,
                    };
                    let assembler = Assembler::new(
                        &shared.connection.scrubber,
                        config.loop_guard,
                        trace,
                        prompt_bytes,
                        self.descriptor.context_tokens,
                    );
                    return Ok(Turn::new(
                        shared.clone(),
                        ticket,
                        lease,
                        response.body,
                        mode,
                        assembler,
                        (first_token_at, first_token),
                    ));
                }
                Err(failure) => failure,
            };
            let (cost, source) = if failure.may_be_billed() {
                bill.charge_all()
            } else {
                bill.release()
            };
            charged = charged.saturating_add(cost);
            shared.settle(&failure, &held, pass);
            // Others may use the slot during the wait.
            drop(held);
            // The disk may be slow, and the time of the body goes on (`11f` round 3). The entry is
            // settled in any case. Without a body there is no other try.
            if let Some(entry) = entry.filter(|_| source == CostSource::Nothing) {
                kept.during(entry.settle(NanoUsd::ZERO)).await;
            }
            let wait = retry::delay(
                &config.retry,
                config.seed,
                step,
                attempts,
                failure.retry_after(),
            )
            .filter(|wait| {
                let next = Instant::now() + *wait;
                failure.retryable() && kept.body.is_some() && next < kept.until(deadline)
            });
            let Some(wait) = wait else {
                self.report_failure(step, tag, prefix, attempts, begun, (charged, source));
                return Err(failure);
            };
            tracing::debug!(step = %step, attempts, wait_ms = millis(wait), "retry");
            last = Some((failure, source));
            sleep(wait).await;
        }
    }

    fn report_failure(
        &self,
        step_id: localrsi_types::id::StepId,
        adapter: Option<ContentHash>,
        prefix: [u64; 4],
        attempts: u32,
        begun: Instant,
        (cost, cost_source): (NanoUsd, CostSource),
    ) {
        let version = |hash| self.adapters.status().into_iter().find(|a| a.hash == hash);
        let report = TurnReport {
            step_id,
            adapter: adapter.and_then(version).map(|a| (a.hash, a.version)),
            stop: StopCause::Failed,
            usage: localrsi_types::inference::TokenUsage::default(),
            usage_estimated: true,
            cost,
            cost_source,
            attempts,
            first_token_ms: None,
            total_ms: millis(begun.elapsed()),
            prefix,
            slot: None,
            reasoning_bytes: 0,
        };
        self.shared.telemetry(|telemetry| telemetry.report(report));
    }

    fn check_adapter(&self, adapter: &LoraAdapterRef) -> Result<(), String> {
        if adapter.version == 0 {
            return Err("version 0 is the base model".to_owned());
        }
        if !self.is_mine(&adapter.base_model) {
            return Err("it was trained on another base model".to_owned());
        }
        match self.descriptor.weights_hash {
            Some(hash) if hash != adapter.base_weights_hash => {
                Err("it was trained on other base weights".to_owned())
            }
            _ => Ok(()),
        }
    }

    /// Makes a checked adapter known to the server.
    async fn announce(
        &self,
        adapter: &LoraAdapterRef,
        directory: String,
    ) -> Result<Handle, String> {
        let name = served_name(adapter);
        let (path, handle) = match self.dialect {
            Dialect::Vllm => ("/v1/load_lora_adapter", Handle::ModelName(name.clone())),
            Dialect::Sglang => ("/load_lora_adapter", Handle::Suffix(name.clone())),
            Dialect::LlamaCpp => {
                // It runs a GGUF copy, which has another hash. The directory is named after ours.
                let hash = adapter.adapter_hash.to_string();
                return self
                    .llama
                    .iter()
                    .find(|loaded| loaded.path.contains(&hash))
                    .map(|loaded| Handle::LlamaId(loaded.id))
                    .ok_or_else(|| {
                        "llama-server must be started with `--lora adapters/<hash>/<file>.gguf`"
                            .to_owned()
                    });
            }
            // Named in each request.
            _ => return Ok(Handle::Directory(directory)),
        };
        let body = json!({ "lora_name": name, "lora_path": directory });
        self.adapter_call(path, &body).await.map(|()| handle)
    }

    async fn adapter_call(&self, path: &str, body: &serde_json::Value) -> Result<(), String> {
        let connection = &self.shared.connection;
        let explain = |failure: Failure| failure.into_error(&connection.scrubber).to_string();
        let reply = connection.post(path, body).await.map_err(explain)?;
        // SGLang can report a failure with status 200.
        if reply.status == 200 && reply.json().get("success") != Some(&json!(false)) {
            Ok(())
        } else {
            Err(explain(connection.refusal(&reply)))
        }
    }
}

#[async_trait]
impl InferenceBackend for Router {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn slots(&self) -> u32 {
        self.shared.admission.limit()
    }

    async fn health(&self) -> Result<(), InferenceError> {
        self.check_health()
            .await
            .map_err(|failure| failure.into_error(&self.shared.connection.scrubber))
    }

    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionStream, InferenceError> {
        if !self.is_mine(&request.model) {
            return Err(unsupported("a model that this backend does not serve"));
        }
        if request.token_logprobs && self.logprobs == Logprobs::None {
            return Err(unsupported("token_logprobs"));
        }
        let turn = tokio::select! {
            biased;
            () = self.shared.config.shutdown.cancelled() => Err(Failure::Shutdown),
            turn = self.start(request) => turn,
        };
        turn.map(Turn::into_stream)
            .map_err(|failure| failure.into_error(&self.shared.connection.scrubber))
    }

    async fn load_adapter(&self, adapter: &LoraAdapterRef) -> Result<(), InferenceError> {
        if !self.descriptor.capabilities.lora_hot_swap {
            return Err(unsupported("lora_hot_swap"));
        }
        let refuse = |reason: String| InferenceError::Adapter {
            adapter: adapter.adapter_hash,
            reason,
        };
        self.check_adapter(adapter).map_err(refuse)?;
        if self.adapters.revive(adapter).map_err(refuse)? {
            return Ok(());
        }
        let (root, copy, dialect) = (
            self.shared.config.project_dir.clone(),
            adapter.clone(),
            self.dialect,
        );
        let directory = tokio::task::spawn_blocking(move || verify(&root, &copy, dialect))
            .await
            .unwrap_or_else(|_| Err("the check was aborted".to_owned()))
            .and_then(|path| {
                let path = path.into_os_string().into_string();
                path.map_err(|_| "the path is not UTF-8".to_owned())
            })
            .map_err(refuse)?;
        let handle = self.announce(adapter, directory).await.map_err(refuse)?;
        self.adapters.insert(adapter.clone(), handle);
        Ok(())
    }

    async fn unload_adapter(&self, adapter: ContentHash) -> Result<(), InferenceError> {
        let Some((reference, _)) = self.adapters.retire(adapter).await else {
            return Ok(());
        };
        let path = match self.dialect {
            Dialect::Vllm => Some("/v1/unload_lora_adapter"),
            Dialect::Sglang => Some("/unload_lora_adapter"),
            _ => None,
        };
        if let Some(path) = path {
            let body = json!({ "lora_name": served_name(&reference) });
            self.adapter_call(path, &body)
                .await
                .map_err(|reason| InferenceError::Adapter { adapter, reason })?;
        }
        self.adapters.remove(adapter);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use localrsi_types::inference::MemoryFootprint;

    use super::*;

    #[test]
    fn fr_036_slots_are_replanned_for_fp16() {
        let mut model = crate::fake::descriptor("m", BackendKind::LlamaCpp);
        model.context_tokens = 32_768;
        model.footprint = MemoryFootprint {
            weights_bytes: 0,
            kv_full_bytes_per_token: 144 * 1024,
            kv_window_bytes_per_token: 0,
            window_tokens: 0,
            fixed_bytes_per_slot: 0,
        };
        assert_eq!(
            fp16_slots(19, &model),
            5,
            "Qwen3-8B on 18 GB, PRD section 2.3"
        );
        assert_eq!(fp16_slots(1, &model), 1);
        // A model whose state does not grow with the context loses nothing.
        model.footprint.kv_full_bytes_per_token = 0;
        model.footprint.fixed_bytes_per_slot = 1 << 20;
        assert_eq!(fp16_slots(19, &model), 19);
    }
}
