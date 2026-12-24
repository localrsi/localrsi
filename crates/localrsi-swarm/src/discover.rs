//! `discover`: the phases `Profile` to `Report` (spec `08`, section 6.1).
//!
//! One [`Stage`] exists per run and each transition consumes it, so no code can go back from the
//! Vault to the search. [`Gate`] is a parameter of [`Stage::<Gating>::certify`] alone.

use std::sync::Arc;

use localrsi_types::{
    data::{DiscoveryHandle, VaultSplitReport},
    error::{StoreError, SwarmError, VerifyError},
    hardware::HostPort,
    id::{ContentHash, HypothesisId},
    inference::{BackendKind, ModelDescriptor},
    num::MicroUsd,
    redact::Redactor,
    schema,
    store::{Lease, RunRecord, SpendSummary},
    swarm::{
        HypothesisStatus, RunConfig, RunPhase, RunReceipt, RunStatus, SwarmConfig, SwarmEvent,
    },
    time::Clock,
    verify::{
        Certification, EvidencePlan, Finalist, FrozenFinalists, Registration, TestResult,
        VaultGate, Verifier,
    },
};
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;

use crate::{
    AttemptLedger, CommandInbox, Gate, Route, SnapshotWriter, SpendMeter, Stores, SwarmDeps,
    core::{
        arena::flag,
        hyps::mark,
        state::{REDUCER_VERSION, RouteHeader, RunHeader, SwarmState},
    },
    frame::{ArrowBatches, Batches},
    gate::screen,
    is_free, report,
    runtime::{
        coordinator::{Coordinator, Halt, LEASE_MS, Ports},
        engine::{Engines, Served, Shared},
        front::Front,
        kernel::Kernel,
        prompt::Levels,
        recover, turn,
    },
    scheduler::lanes::MAX_LANES,
    search::island::{island_count, partition},
    store::{
        access::conflict,
        control::{ControlStore, Side},
        sqlite::backend,
    },
};

const MAX_ROUTES: usize = 8;
/// `08`, section 1.2: an answer is one action.
const MAX_OUTPUT: u32 = 384;
/// MT-12. A larger screen would weaken the threshold of every finalist.
const MAX_FINALISTS: u32 = 64;

/// What every stage has. No model, no data and no Vault can be reached from here.
pub(crate) struct RunContext {
    pub(crate) stores: Stores,
    pub(crate) lease: Lease,
    pub(crate) config: SwarmConfig,
    /// Counts and hashes of the split. Not the ticket.
    pub(crate) vault: VaultSplitReport,
    pub(crate) host: Arc<dyn HostPort>,
    pub(crate) verifier: Arc<dyn Verifier>,
    pub(crate) model: Option<ModelDescriptor>,
    pub(crate) adapter: Option<ContentHash>,
    /// The columns agents could see, for the report.
    pub(crate) columns: String,
    /// The tables and columns agents could see, which a statement may name in backticks.
    pub(crate) names: Arc<Vec<String>>,
    cancel: CancellationToken,
}

/// One value exists per run. Each transition consumes it.
pub(crate) struct Stage<P> {
    ctx: RunContext,
    data: P,
}

pub(crate) struct Scout {
    coordinator: Coordinator,
}

pub(crate) struct Challenge {
    coordinator: Coordinator,
}

pub(crate) struct Freeze {
    frozen: FrozenFinalists,
    front: Front,
}

pub(crate) struct Gating {
    frozen: FrozenFinalists,
    front: Front,
}

pub(crate) struct Report {
    frozen: FrozenFinalists,
    certification: Certification,
    front: Front,
}

/// Everything that can talk to a model or read data. It ends up in [`Engines`].
struct Tools {
    discovery: DiscoveryHandle,
    routes: Vec<Route>,
    meter: Option<Arc<dyn SpendMeter>>,
    batches: Arc<dyn Batches>,
    redactor: Arc<dyn Redactor>,
    clock: Arc<dyn Clock>,
    nonce_key: ContentHash,
}

/// [`SwarmDeps`] with the sandbox behind [`Batches`], so that tests can do without Arrow.
pub(crate) struct Deps {
    pub(crate) stores: Stores,
    pub(crate) lease: Lease,
    pub(crate) discovery: DiscoveryHandle,
    pub(crate) routes: Vec<Route>,
    pub(crate) meter: Option<Arc<dyn SpendMeter>>,
    pub(crate) batches: Arc<dyn Batches>,
    pub(crate) verifier: Arc<dyn Verifier>,
    pub(crate) redactor: Arc<dyn Redactor>,
    pub(crate) clock: Arc<dyn Clock>,
    pub(crate) host: Arc<dyn HostPort>,
    pub(crate) nonce_key: [u8; 32],
    pub(crate) events: broadcast::Sender<SwarmEvent>,
    pub(crate) snapshots: SnapshotWriter,
    pub(crate) commands: CommandInbox,
}

impl From<SwarmDeps> for Deps {
    fn from(deps: SwarmDeps) -> Self {
        let SwarmDeps {
            stores,
            lease,
            discovery,
            routes,
            meter,
            sandbox,
            verifier,
            redactor,
            clock,
            host,
            nonce_key,
            events,
            snapshots,
            commands,
        } = deps;
        let batches = Arc::new(ArrowBatches(sandbox));
        Self {
            stores,
            lease,
            discovery,
            routes,
            meter,
            batches,
            verifier,
            redactor,
            clock,
            host,
            nonce_key,
            events,
            snapshots,
            commands,
        }
    }
}

/// Runs or resumes. Every stage is boxed: the state machine of the whole run is several times a
/// frame, and below the deepest stage the engine still has to plan the queries of the Vault. In an
/// unoptimized build the two did not fit together into the 2 MiB of a test thread (`11b`, P2-M2).
pub(crate) async fn drive(
    config: SwarmConfig,
    deps: Deps,
    gate: Gate,
    cancel: CancellationToken,
) -> Result<RunReceipt, SwarmError> {
    check(&config, &deps.routes)?;
    let Deps {
        stores,
        lease,
        discovery,
        routes,
        meter,
        batches,
        verifier,
        redactor,
        clock,
        host,
        nonce_key,
        events,
        snapshots,
        commands,
    } = deps;
    let run = stores.runs.run(lease.run_id).await?;
    match &run.run.config {
        RunConfig::Discover { config: stored } if **stored == config => {}
        _ => return Err(conflict("this run", "a resume with another configuration").into()),
    }
    if run.split_hash != Some(gate.report().split_hash) {
        return Err(conflict("this run", "a vault of another split").into());
    }
    let lease = stores.runs.renew_lease(&lease, LEASE_MS).await?;
    let ports = Ports {
        store: Arc::clone(&stores.control),
        runs: Arc::clone(&stores.runs),
        clock: Arc::clone(&clock),
        host: Arc::clone(&host),
        events,
        snapshots,
        commands: commands.receiver,
    };
    let ctx = RunContext {
        model: routes
            .first()
            .map(|route| route.backend.descriptor().clone()),
        adapter: routes
            .first()
            .and_then(|route| route.adapter.as_ref())
            .map(|adapter| adapter.adapter_hash),
        columns: report::columns(discovery.schema()),
        names: Arc::new(report::names(discovery.schema())),
        vault: gate.report().clone(),
        stores,
        lease,
        config,
        host,
        verifier,
        cancel,
    };
    if run.status == RunStatus::Completed {
        let stored = ctx.stores.control.run_receipt(ctx.lease.run_id).await?;
        let stored =
            stored.ok_or_else(|| conflict("a completed run", "one without its receipt"))?;
        return Ok(serde_json::from_str(&stored.body_json).map_err(StoreError::from)?);
    }
    if run.status != RunStatus::Running {
        ctx.stores
            .runs
            .set_status(&ctx.lease, RunStatus::Running)
            .await?;
    }
    let freeze = match ctx.stores.runs.frozen(ctx.lease.run_id).await? {
        // CP-86: whatever the crash interrupted, the finalists stay the same.
        Some(frozen) => {
            drop((discovery, routes, batches));
            let front = Front::start(ports, &ctx.lease).await?;
            Stage {
                ctx,
                data: Freeze { frozen, front },
            }
        }
        None => {
            let tools = Tools {
                discovery,
                routes,
                meter,
                batches,
                redactor,
                clock,
                nonce_key: ContentHash(nonce_key),
            };
            let scout = Box::pin(Stage::open(ctx, tools, ports, &run)).await?;
            let challenge = Box::pin(scout.finish()).await?;
            Box::pin(challenge.freeze()).await?
        }
    };
    let gating = Box::pin(freeze.commit()).await?;
    let report = Box::pin(gating.certify(gate)).await?;
    Box::pin(report.write()).await
}

/// Rejects what no layer below checks. Exit code 2.
pub(crate) fn check(config: &SwarmConfig, routes: &[Route]) -> Result<(), SwarmError> {
    schema::check("swarm_config", config.schema_version, schema::SWARM_CONFIG)
        .map_err(StoreError::from)?;
    let known = |route: &Route| route.known_price().is_some_and(|price| !is_free(price));
    let priced = routes.iter().any(known);
    let lanes: u64 = routes
        .iter()
        .map(|route| u64::from(route.max_lanes.max(1)))
        .sum();
    let limits = &config.agent;
    let faults = [
        (
            !(1..=1_000).contains(&config.trajectories),
            "trajectories must be 1 to 1000",
        ),
        (
            routes.is_empty() || routes.len() > MAX_ROUTES,
            "a run needs 1 to 8 model routes",
        ),
        (
            !routes.iter().any(|route| route.falsify),
            "at least one route must serve Skeptics",
        ),
        (
            lanes > MAX_LANES as u64,
            "all routes together may have at most 128 lanes",
        ),
        (
            !(1..=MAX_FINALISTS).contains(&config.max_finalists),
            "max_finalists must be 1 to 64",
        ),
        (
            !(1..=1_000).contains(&limits.max_steps),
            "max_steps must be 1 to 1000",
        ),
        (
            !(1..=16).contains(&config.skeptics_per_candidate),
            "skeptics_per_candidate must be 1 to 16",
        ),
        (
            limits.max_step_attempts == 0,
            "max_step_attempts must be at least 1",
        ),
        // ARC-40. An unknown price is not a price of zero.
        (
            routes.iter().any(|route| route.known_price().is_none()),
            "the price of a remote model is not known",
        ),
        (
            priced && config.budget.max_spend.is_none(),
            "a priced model needs max_spend",
        ),
    ];
    match faults.into_iter().find(|(fault, _)| *fault) {
        Some((_, reason)) => Err(SwarmError::Config {
            reason: reason.to_owned(),
        }),
        None => Ok(()),
    }
}

/// Weights and name of a model as part of every `input_hash` (CP-20).
fn model_hash(model: &ModelDescriptor) -> Result<ContentHash, StoreError> {
    let identity = (&model.id, &model.backend_model, model.weights_hash);
    Ok(ContentHash::of_json("localrsi.model.v1", &identity)?)
}

fn route_header(routes: &[Route], index: usize) -> Result<RouteHeader, StoreError> {
    let route = &routes[index];
    let model = route.backend.descriptor();
    let price = route.known_price().unwrap_or(model.price);
    // Routes to one address share its cache and its memory.
    let server = |other: &Route| {
        let other = other.backend.descriptor();
        model.endpoint.is_some()
            && (other.backend, &other.endpoint) == (model.backend, &model.endpoint)
    };
    let capabilities = &model.capabilities;
    Ok(RouteHeader {
        model: model.id.clone(),
        model_hash: model_hash(model)?,
        base_weights: model.weights_hash,
        adapter: route.adapter.as_ref().map(|adapter| adapter.adapter_hash),
        adapter_version: route.adapter.as_ref().map_or(0, |adapter| adapter.version),
        lanes: route.max_lanes.max(1),
        cost_milli: route.cost_milli.max(1),
        falsify: route.falsify,
        context_tokens: model.context_tokens,
        max_output: MAX_OUTPUT,
        prefix_cache: capabilities.prefix_cache,
        // Slots of these servers own their cache. The others share one between all requests.
        lane_cache: capabilities.prefix_cache
            && matches!(model.backend, BackendKind::LlamaCpp | BackendKind::Ollama),
        hot_swap: capabilities.lora_hot_swap,
        server: routes.iter().position(server).unwrap_or(index) as u8,
        // A server that nobody here started answers `restart` with `Unsupported`.
        owned: !matches!(model.backend, BackendKind::RemoteApi | BackendKind::Replay),
        price_prompt: price.prompt.0,
        price_completion: price.completion.0,
    })
}

impl RunContext {
    async fn phase(&self) -> Result<RunPhase, StoreError> {
        Ok(self.stores.runs.run(self.lease.run_id).await?.phase)
    }

    /// Runs agents until `reached`. A run that stops earlier can be resumed.
    async fn search(
        &self,
        mut coordinator: Coordinator,
        until: RunPhase,
    ) -> Result<Coordinator, SwarmError> {
        match coordinator
            .run_until(|state| state.phase >= until, &self.cancel)
            .await
        {
            Ok(Halt::Reached) => Ok(coordinator),
            Ok(Halt::Drained) | Err(SwarmError::Cancelled) => Err(self
                .leave(
                    self.close(coordinator).await?,
                    RunStatus::Paused,
                    SwarmError::Cancelled,
                )
                .await),
            Err(error @ SwarmError::Data(_)) => {
                tracing::error!(%error, "a data source broke its isolation, so the run has stopped");
                Err(self
                    .leave(self.close(coordinator).await?, RunStatus::Failed, error)
                    .await)
            }
            Err(error) => Err(error),
        }
    }

    /// Writes what is left of the search and lets go of everything an agent could use.
    async fn close(&self, coordinator: Coordinator) -> Result<Front, SwarmError> {
        let (state, engines, ports) = coordinator.finish().await?;
        drop((state, engines));
        Ok(Front::start(ports, &self.lease).await?)
    }

    /// The run ends early, because `why`. Everything done so far is kept, and it can go on later.
    async fn leave(&self, front: Front, status: RunStatus, why: SwarmError) -> SwarmError {
        let paused = async {
            self.stores.runs.set_status(&self.lease, status).await?;
            front.show(self.phase().await?, status).await?;
            drop(front);
            self.stores.runs.release_lease(self.lease.clone()).await
        };
        match paused.await {
            Ok(()) => why,
            Err(error) => error.into(),
        }
    }

    /// Chosen from Discovery results only (MT-12), sorted by ID, with every Vault query written.
    async fn finalists(
        &self,
        state: &SwarmState,
        engines: &Arc<Engines>,
    ) -> Result<FrozenFinalists, SwarmError> {
        let store = &self.stores.control;
        let mut survivors: Vec<(HypothesisId, TestResult, ContentHash)> = Vec::new();
        for row in &state.hyps.rows {
            // CP-75: what no battery could decide is listed and never certified.
            if row.status == HypothesisStatus::Survived && !row.has(mark::UNRESOLVED) {
                let (result, receipt, _) = store.evidence(row.id).await?;
                survivors.push((row.id, result, receipt));
            }
        }
        let m_run = state.counters.m_run;
        let pairs = survivors.iter().map(|(id, result, _)| (result.p, *id));
        let (screen, chosen) =
            screen(pairs, m_run, self.config.max_finalists).map_err(VerifyError::from)?;
        let mut finalists = Vec::with_capacity(chosen.len());
        for (at, id) in chosen.into_iter().enumerate() {
            let found = survivors.iter().find(|(survivor, ..)| *survivor == id);
            let (_, discovery, falsification_hash) = found
                .cloned()
                .ok_or_else(|| conflict("a finalist", "no evidence"))?;
            let claim = store.claim(id).await?;
            let claim_hash = turn::claim_hash(&claim)
                .ok_or_else(|| conflict("a claim", "one without a hash"))?;
            finalists.push(Finalist {
                finding: format!("F-{:04}", at + 1),
                registration: Registration {
                    hypothesis_id: id,
                    claim_hash,
                },
                claim,
                discovery,
                falsification_hash,
                vault_checks: EvidencePlan {
                    claim_hash,
                    queries: Vec::new(),
                },
            });
        }
        let mut sealed = Vec::with_capacity(finalists.len());
        for finalist in &finalists {
            let request = engines.request(&finalist.claim.measurement.sql);
            sealed.push(engines.discovery.fingerprint(&request).await?);
        }
        let engines = Arc::clone(engines);
        let planned = tokio::task::spawn_blocking(move || {
            let (schema, ontology) = (engines.discovery.schema(), engines.discovery.ontology());
            for (finalist, sealed) in finalists.iter_mut().zip(&sealed) {
                let mut plan = engines.verifier.plan_evidence(
                    &finalist.claim,
                    sealed,
                    schema,
                    ontology,
                    &[],
                )?;
                plan.queries
                    .retain(|query| query.falsifier.reruns_on_vault());
                finalist.vault_checks = plan;
            }
            Ok::<_, VerifyError>(finalists)
        });
        Ok(FrozenFinalists {
            schema_version: schema::FROZEN_FINALISTS,
            run_id: self.lease.run_id,
            split_hash: self.vault.split_hash,
            vault_fingerprint: self.vault.vault_fingerprint,
            correction: self.config.correction,
            alpha: self.config.alpha,
            m_run,
            screen,
            finalists: planned.await.map_err(backend)??,
        })
    }
}

impl Stage<Scout> {
    /// Rebuilds the state from the log, or starts one (section 8.1).
    async fn open(
        ctx: RunContext,
        tools: Tools,
        ports: Ports,
        run: &RunRecord,
    ) -> Result<Self, SwarmError> {
        match run.phase {
            RunPhase::Seal => {
                let runs = &ctx.stores.runs;
                runs.advance_phase(&ctx.lease, RunPhase::Seal, RunPhase::Profile)
                    .await?;
            }
            RunPhase::Profile | RunPhase::Scout | RunPhase::Challenge | RunPhase::Freeze => {}
            RunPhase::Connect | RunPhase::Gate | RunPhase::Report => {
                return Err(conflict("a run without a sealed vault or a freeze", "scout").into());
            }
        }
        let Tools {
            discovery,
            routes,
            meter,
            batches,
            redactor,
            clock,
            nonce_key,
        } = tools;
        let store: Arc<dyn ControlStore> = Arc::clone(&ctx.stores.control);
        let served = (0..routes.len())
            .map(|index| route_header(&routes, index))
            .collect::<Result<Vec<_>, _>>()?;
        let now = clock.now().0;
        let known = recover::rebuild(&store, ctx.lease.run_id, run.run.config_hash).await?;
        let (header, levels, kernel) = if let Some((header, state)) = known {
            let of = |routes: &[RouteHeader]| -> Vec<_> {
                routes
                    .iter()
                    .map(|route| (route.model_hash, route.adapter))
                    .collect()
            };
            if of(&header.routes) != of(&served) {
                let reason = "the run was started with other models".to_owned();
                return Err(SwarmError::Config { reason });
            }
            let attempts = store.attempts(ctx.lease.run_id).await?;
            if let Some(meter) = &meter {
                // `11`, H-4: the failed turns of an open step are in the store when it ends. Of
                // the turn in flight, the store has every try (`11f`, H-4).
                let open = state.slots.iter().filter(|slot| slot.has(flag::STEP_OPEN));
                let tries: u64 = open
                    .map(|slot| u64::from(slot.wasted_spend) + slot.lost(&attempts))
                    .sum();
                let SpendSummary {
                    settled, reserved, ..
                } = run.spend;
                meter.carry_over(MicroUsd(settled.0 + reserved.0 + tries));
            }
            let levels = Levels::load(&*store, &header.levels).await?;
            let kernel = Kernel::resume(state, ctx.lease.epoch, attempts, now)?;
            (header, levels, kernel)
        } else {
            let config = &ctx.config;
            let islands = island_count(config.islands, config.trajectories);
            let (schema, ontology) = (discovery.schema(), discovery.ontology());
            let space = partition(schema, ontology, islands, config.seed);
            let levels = Levels::new(schema, ontology, &space, config.focus.as_ref());
            let header = RunHeader {
                reducer_version: REDUCER_VERSION,
                run_id: ctx.lease.run_id,
                seed: config.seed,
                config_hash: run.run.config_hash,
                nonce_key,
                trajectories: config.trajectories,
                skeptics_per_candidate: config.skeptics_per_candidate as u8,
                migration_interval: config.migration_interval,
                archive_max_cells: config.archive_max_cells,
                limits: config.agent,
                policy: config.control,
                budget: config.budget,
                routes: served,
                space,
                levels: levels.hashes(),
            };
            let side = Side {
                blobs: levels.blobs(),
                ..Side::default()
            };
            let kernel = Kernel::open(header.clone(), now, Some(Box::new(side)))?;
            (header, levels, kernel)
        };
        if let Some(meter) = &meter {
            meter.record_in(AttemptLedger::new(&ctx.stores, ctx.lease.clone()));
        }
        let engines = Engines {
            store,
            header: Arc::new(header),
            levels,
            served: routes
                .into_iter()
                .map(|route| Served::new(route.backend, route.adapter))
                .collect(),
            meter,
            discovery,
            batches,
            verifier: Arc::clone(&ctx.verifier),
            redactor,
            limits: ctx.config.query,
            sandbox_limits: ctx.config.sandbox,
            shared: Shared::default(),
        };
        let coordinator = Coordinator::new(kernel, Arc::new(engines), ctx.lease.clone(), ports);
        Ok(Self {
            ctx,
            data: Scout { coordinator },
        })
    }

    pub(crate) async fn finish(self) -> Result<Stage<Challenge>, SwarmError> {
        let coordinator = self
            .ctx
            .search(self.data.coordinator, RunPhase::Challenge)
            .await?;
        Ok(Stage {
            ctx: self.ctx,
            data: Challenge { coordinator },
        })
    }
}

impl Stage<Challenge> {
    /// Waits for the last Skeptic, then lets go of every model and of the data.
    pub(crate) async fn freeze(self) -> Result<Stage<Freeze>, SwarmError> {
        let coordinator = self
            .ctx
            .search(self.data.coordinator, RunPhase::Freeze)
            .await?;
        let (state, engines, ports) = coordinator.finish().await?;
        let frozen = self.ctx.finalists(&state, &engines).await?;
        drop(state);
        // A second owner would be an effect of an agent that still runs.
        let engines = Arc::into_inner(engines)
            .ok_or_else(|| conflict("a quiet run", "a freeze with work in flight"))?;
        drop(engines);
        let front = Front::start(ports, &self.ctx.lease).await?;
        Ok(Stage {
            ctx: self.ctx,
            data: Freeze { frozen, front },
        })
    }
}

impl Stage<Freeze> {
    /// Both writes survive power loss. A repeat after a crash finds them done.
    pub(crate) async fn commit(self) -> Result<Stage<Gating>, SwarmError> {
        let Freeze { frozen, front } = self.data;
        let runs = &self.ctx.stores.runs;
        runs.freeze(&self.ctx.lease, &frozen).await?;
        if self.ctx.phase().await? == RunPhase::Freeze {
            runs.advance_phase(&self.ctx.lease, RunPhase::Freeze, RunPhase::Gate)
                .await?;
        }
        front.show(RunPhase::Gate, RunStatus::Running).await?;
        Ok(Stage {
            ctx: self.ctx,
            data: Gating { frozen, front },
        })
    }
}

impl Stage<Gating> {
    /// The gate charges the ledger, opens the Vault once, evaluates and stores the certificates.
    pub(crate) async fn certify(self, gate: Gate) -> Result<Stage<Report>, SwarmError> {
        let Gating { frozen, front } = self.data;
        let certified = tokio::select! {
            biased;
            () = self.ctx.cancel.cancelled() => None,
            certified = gate.certify(&frozen) => Some(certified?),
        };
        drop(gate);
        let Some(certification) = certified else {
            return Err(self
                .ctx
                .leave(front, RunStatus::Paused, SwarmError::Cancelled)
                .await);
        };
        if self.ctx.phase().await? == RunPhase::Gate {
            self.ctx
                .stores
                .runs
                .advance_phase(&self.ctx.lease, RunPhase::Gate, RunPhase::Report)
                .await?;
        }
        front.show(RunPhase::Report, RunStatus::Running).await?;
        Ok(Stage {
            ctx: self.ctx,
            data: Report {
                frozen,
                certification,
                front,
            },
        })
    }
}

impl Stage<Report> {
    /// The receipt is stored before the files, so a repeat writes the same ones.
    pub(crate) async fn write(self) -> Result<RunReceipt, SwarmError> {
        let Report {
            frozen,
            certification,
            front,
        } = self.data;
        let (ctx, control) = (&self.ctx, &self.ctx.stores.control);
        let receipt = report::receipt(ctx, &frozen, &certification).await?;
        let stored = report::stored(&receipt)?;
        ctx.stores.runs.put_receipt(&ctx.lease, &stored).await?;
        let text = report::render(ctx, &frozen, &certification, &receipt).await?;
        control.save("report.md", text.into_bytes()).await?;
        control.export(ctx.lease.run_id).await?;
        let body = serde_json::to_vec_pretty(&receipt).map_err(StoreError::from)?;
        control.save("receipt.json", body).await?;
        control.finish(&ctx.lease, &stored).await?;
        front.show(RunPhase::Report, RunStatus::Completed).await?;
        drop(front);
        ctx.stores.runs.release_lease(ctx.lease.clone()).await?;
        Ok(receipt)
    }
}
