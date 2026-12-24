//! B1, TrapBench-50 (`06` section 2): generated databases through the whole `discover` pipeline,
//! graded by the oracle, with the `naive_swarm` arm and a replay of every run.
//!
//! The `smoke` and `dev` profiles drive the swarm with a scripted model: Scouts propose the claim
//! that the harness injects (section 2.5) and, in signal scenarios, the planted one, and Skeptics
//! ask for every built-in falsifier. That measures the verification pipeline, not a model. With
//! `--endpoint` the same harness drives a real model, as the gate profile requires.

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use clap::Parser;
use futures_util::stream;
use localrsi_swarm::Route;
use localrsi_types::{
    error::InferenceError,
    id::{ContentHash, RunId},
    inference::{
        BackendKind, ChatRole, CompletionChunk, CompletionRequest, CompletionStream, FinishReason,
        InferenceBackend, LoraAdapterRef, ModelDescriptor, TokenUsage,
    },
    redact::{Redacted, Redactor},
    swarm::{HypothesisCandidate, HypothesisStatus},
    verify::FalsifierKind,
};
use serde_json::{Map, Value, json};

use super::{
    Envelope, Evaluated, GateRow, Trial, bench_dir, metric, number,
    trapbench::{self, Claim, Database, Kind, Measure, Scale, SplitKind, TrialOutcome, Verdict},
};
use crate::{
    app::{App, write_atomic},
    cli::{B1Args as SuiteArgs, DiscoverArgs, Exit, ProfileArg},
    discover::{self, Launch, Memory, Mode, Source, SourceRecord},
    exit::refuse,
    host::Footprint,
    model::{self, BackendChoice},
};

#[cfg(test)]
pub(crate) mod tests;

/// Section 2.5: the gate needs 5 data seeds of all 50 scenarios.
const GATE_SIGNALS: u64 = 125;
const GATE_TRAPS: u64 = 125;
/// At most this many certified claims are scored per database (section 2.5).
const SCORED_PER_DATABASE: usize = 3;
const ALPHA_FIRST_LOOK: f64 = 0.025;
const NAIVE_ALPHA: f64 = 0.05;

/// Statement prefixes of scripted claims. Letters, so that the grounding check sees no number.
const TAGS: [&str; 2] = ["[claim A]", "[claim B]"];

struct Plan {
    units: Vec<&'static str>,
    seeds: Vec<u64>,
    scale: Scale,
    trajectories: u32,
    max_hours: f64,
}

fn plan(profile: ProfileArg, seed: u64) -> Plan {
    match profile {
        ProfileArg::Smoke => Plan {
            units: vec!["S1-1", "E1"],
            seeds: vec![seed],
            scale: Scale::Smoke,
            trajectories: 4,
            max_hours: 0.05,
        },
        // Smoke tables. FB-2 needs strata of 30 rows per arm covering 80% of rows (`05` section
        // 6.2, P2-L5), and a one-campaign arm has about 75 Discovery rows here, so the noise
        // traps stay unresolved Candidates, never reach the Vault and count as missed
        // (`a_noise_claim_on_smoke_tables_is_undecided_and_never_certified`). The full tables of
        // the gate resolve them, but a full-size unit here outgrows the swarm's 48 MB governor.
        ProfileArg::Dev | ProfileArg::Nightly => Plan {
            units: trapbench::SCENARIOS.to_vec(),
            seeds: vec![seed],
            scale: Scale::Smoke,
            trajectories: 8,
            max_hours: 0.1,
        },
        ProfileArg::Gate => Plan {
            units: trapbench::SCENARIOS.to_vec(),
            seeds: (0..5).map(|k| seed.wrapping_add(k)).collect(),
            scale: Scale::Full,
            trajectories: 20,
            max_hours: 2.0,
        },
    }
}

fn live(suite: &SuiteArgs) -> bool {
    suite.backend.endpoint.is_some() || suite.backend.provider != crate::cli::ProviderArg::Local
}

/// What a run measures (`11d` P5-A, Critical). The scripted model hands every Scout the claims of
/// its database, the planted signal among them, so its recall is how many supplied answers survive
/// verification and not what a swarm discovers. Its receipt and every trial say so, and only a run
/// with a model can be read as discovery.
pub(super) fn harness(live: bool) -> &'static str {
    if live {
        "live_model_discovery"
    } else {
        "scripted_verifier_fixture"
    }
}

pub fn estimate(suite: &SuiteArgs) -> String {
    let plan = plan(suite.suite.profile, 0);
    let units = plan.units.len() * plan.seeds.len();
    let (tokens, model) = if live(suite) {
        (
            units as u64 * u64::from(plan.trajectories) * 2_048,
            "the configured model",
        )
    } else {
        (0, "the scripted model (no tokens)")
    };
    format!(
        "b1 ({}): {units} databases x {} trajectories with {model}; at most {tokens} output \
         tokens, about {} MB of CSV, each run replayed once",
        super::profile_name(suite.suite.profile),
        plan.trajectories,
        units * if plan.scale == Scale::Full { 12 } else { 2 }
    )
}

// ---------------------------------------------------------------- the scripted model

/// Answers by archetype, read from the system prompt. Only the claims of this database.
struct Scripted {
    descriptor: ModelDescriptor,
    claims: Vec<String>,
    next: AtomicUsize,
    redactor: Arc<dyn Redactor>,
}

fn answer(summary: &str) -> String {
    json!({"action": "answer", "summary": summary}).to_string()
}

#[async_trait]
impl InferenceBackend for Scripted {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn slots(&self) -> u32 {
        16
    }

    async fn health(&self) -> Result<(), InferenceError> {
        Ok(())
    }

    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionStream, InferenceError> {
        let system = request
            .messages
            .first()
            .filter(|message| message.role == ChatRole::System)
            .map_or("", |message| message.content.get().as_str());
        let turn = request
            .messages
            .iter()
            .filter(|message| message.role == ChatRole::Assistant)
            .count();
        let text = if system.contains("You examine one claim") {
            match FalsifierKind::ALL.get(turn) {
                Some(kind) => {
                    json!({"action": "check", "check": {"falsifier": falsifier(*kind)}}).to_string()
                }
                None => answer("every built-in check has run"),
            }
        } else if system.contains("You are one of many analysts") && turn == 0 {
            let at = self.next.fetch_add(1, Ordering::Relaxed);
            self.claims
                .get(at % self.claims.len().max(1))
                .cloned()
                .unwrap_or_else(|| answer("nothing to claim"))
        } else {
            answer("done")
        };
        let prompt: usize = request
            .messages
            .iter()
            .map(|message| message.content.get().len())
            .sum();
        let usage = TokenUsage {
            prompt_tokens: (prompt / 4) as u32,
            cached_prompt_tokens: 0,
            completion_tokens: (text.len() / 4).max(1) as u32,
        };
        let chunks = [
            CompletionChunk::Text {
                delta: Redacted::text(&*self.redactor, &text),
            },
            CompletionChunk::Finished {
                reason: FinishReason::Stop,
                usage,
            },
        ];
        Ok(Box::pin(stream::iter(chunks.into_iter().map(Ok))))
    }

    async fn load_adapter(&self, _adapter: &LoraAdapterRef) -> Result<(), InferenceError> {
        Ok(())
    }

    async fn unload_adapter(&self, _adapter: ContentHash) -> Result<(), InferenceError> {
        Ok(())
    }
}

const fn falsifier(kind: FalsifierKind) -> &'static str {
    match kind {
        FalsifierKind::EtlOutage => "etl_outage",
        FalsifierKind::SimpsonParadox => "simpson_paradox",
        FalsifierKind::Leakage => "leakage",
        FalsifierKind::NaiveBaseline => "naive_baseline",
        FalsifierKind::Fragility => "fragility",
    }
}

/// The claims a scripted Scout may make: the injected one, and the planted one in signals.
fn scripted(db: &Database) -> Vec<(&'static str, Claim)> {
    let mut claims = vec![(TAGS[0], db.injected.clone())];
    if let Some(planted) = &db.planted {
        claims.push((TAGS[1], planted.clone()));
    }
    claims
}

/// Column of the amount in the fact table of every skin (`06` section 2.2).
const AMOUNT: usize = 7;

/// The claim as an analyst would register it, with a lineage that names every column of its
/// segment, whatever table it is in.
pub(super) fn claim_action(tag: &str, db: &Database, claim: &Claim) -> String {
    // The first column of the calendar is the day of the event, which the lineage has a field for.
    let calendar = db.tables.get(5);
    let day = |condition: &&trapbench::Condition| {
        calendar.is_some_and(|calendar| {
            condition.table == calendar.name && calendar.columns.first() == Some(&condition.column)
        })
    };
    // A column of another table is named with it: a bare name means the claim's own table.
    let mut features: Vec<String> = Vec::new();
    for condition in claim.predicate.iter().filter(|c| !day(c)) {
        let name = if condition.table == db.outcome_table {
            condition.column.clone()
        } else {
            format!("{}.{}", condition.table, condition.column)
        };
        if !features.contains(&name) {
            features.push(name);
        }
    }
    // A window compares one range of days with those before it. A segment inside a window, or two
    // windows, are another comparison, and only the SQL of the claim can say it.
    let window = match claim.predicate.as_slice() {
        [condition] if day(&condition) => single_range(&condition.value),
        _ => None,
    };
    let amount = db
        .table(&db.outcome_table)
        .and_then(|table| table.columns.get(AMOUNT))
        .map_or("", String::as_str);
    let (measure, subject, sql, test) = match claim.measure {
        Measure::Rate => (
            db.outcome_column.as_str(),
            db.outcome_column.as_str(),
            claim.rate_sql(db),
            "two_proportion_z",
        ),
        Measure::MeanAmount => (amount, amount, claim.moments_sql(db), "welch_t"),
        Measure::Volume => (
            "*",
            "the number of rows per site and day",
            claim.moments_sql(db),
            "welch_t",
        ),
    };
    let segment = if features.is_empty() {
        "the event day".to_owned()
    } else {
        features.join(", ")
    };
    json!({"action": "claim", "claim": {
        "statement": format!(
            "{tag} {subject} differs between rows that match the segment on {segment} and all \
             other rows"
        ),
        "table": db.outcome_table,
        // Facts repeat per entity and their own key has planted duplicates, so the analyst
        // names the entity for clustering and the event time for the outage check.
        "key": [fact_entity(db)],
        "event_time": db.event_time_column,
        "measure": measure,
        "features": features,
        "window": window,
        "sql": sql,
        "test": test,
        "direction": "two_sided",
    }})
    .to_string()
}

/// `[[first, last]]` as a half-open range of days. `None` for two ranges.
fn single_range(value: &Value) -> Option<[String; 2]> {
    let [range] = value.as_array()?.as_slice() else {
        return None;
    };
    let day = |at: usize| range.get(at)?.as_str();
    Some([day(0)?.to_owned(), trapbench::day_after(day(1)?)?])
}

/// The entity column of the fact table: its second column in every skin (`06` section 2.2).
fn fact_entity(db: &Database) -> &str {
    db.table(&db.outcome_table)
        .and_then(|table| table.columns.get(1))
        .map_or("", String::as_str)
}

// ---------------------------------------------------------------- one database

/// The ontology every scenario gets: the same 7 logical tables, so it tells nothing about the
/// scenario. Facts and touches split, dimensions are static reference data.
///
/// Two things in it are what an operator knows about such a schema and the engine cannot infer.
/// A touch belongs to a fact, although planted duplicates of facts keep the link from being found.
/// And the outcome may be read, although it is set after the row: under a split by time a name like
/// `churned` is otherwise withheld (VLT-05), and no claim about it can be registered.
pub(crate) fn ontology(db: &Database) -> String {
    let name = |index: usize| db.tables.get(index).map_or("", |t| t.name.as_str());
    let column = |index: usize, at: usize| {
        db.tables
            .get(index)
            .and_then(|t| t.columns.get(at))
            .map_or("", String::as_str)
    };
    let mut out = String::from("version: 1\ntables:\n");
    let mut table = |table: &str, body: String| {
        out.push_str(&format!("  - name: {table}\n{body}"));
    };
    let fixed = "    class: static\n    reason: reference data of the benchmark schema\n";
    for index in [1, 2, 5] {
        table(name(index), fixed.to_owned());
    }
    let clear = format!("    clear: [{}]\n", db.outcome_column);
    match db.split {
        SplitKind::Temporal => {
            table(name(0), fixed.to_owned());
            let event = format!(
                "    class: temporal\n    column: {}\n{clear}",
                db.event_time_column
            );
            table(name(3), event);
            table(
                name(4),
                format!("    class: temporal\n    column: {}\n", column(4, 3)),
            );
            table(
                name(6),
                format!("    class: temporal\n    column: {}\n", column(6, 1)),
            );
        }
        SplitKind::Entity => {
            for (index, at) in [(0, 0), (3, 1), (4, 1)] {
                let clear = if index == 3 { clear.as_str() } else { "" };
                table(
                    name(index),
                    format!(
                        "    class: entity\n    column: {}\n{clear}",
                        column(index, at)
                    ),
                );
            }
            table(name(6), fixed.to_owned());
        }
    }
    out.push_str(&format!(
        "relations:\n  - {{from: {}, columns: [{}], to: {}, to_columns: [{}]}}\n",
        name(4),
        column(4, 2),
        name(3),
        column(3, 0)
    ));
    out
}

#[derive(clap::Parser)]
struct Unit {
    #[command(flatten)]
    args: DiscoverArgs,
}

struct Ran {
    run_id: RunId,
    m_run: u64,
    hypotheses: Vec<HypothesisCandidate>,
    vault_p: Vec<(localrsi_types::id::HypothesisId, f64)>,
    tokens: u64,
    grounding: localrsi_swarm::Grounding,
}

/// What the swarm owned before its source opened, for [`discover::execute`]. Nothing: this
/// process also holds the generated databases, earlier units and the pages its allocator kept,
/// so only what a run grows after opening is governed (`08` section 7.3). B4 measures the swarm's
/// own footprint.
const HARNESS: Memory = Memory {
    own: Some(Footprint::NOTHING),
    memo_bytes: discover::MEMO_BYTES,
};

async fn run_unit(
    app: &App,
    suite: &SuiteArgs,
    db: &Database,
    ontology: &str,
    dir: &Path,
    plan: &Plan,
) -> anyhow::Result<Ran> {
    let data = dir.join("data");
    app.private_dir(&data)?;
    db.write_csv(&data)?;
    let ontology_file = dir.join("ontology.yaml");
    write_atomic(&ontology_file, ontology.as_bytes())?;
    let split = match db.split {
        SplitKind::Temporal => "temporal",
        SplitKind::Entity => "entity",
    };
    let trajectories = plan.trajectories.to_string();
    let hours = plan.max_hours.to_string();
    let data_arg = data.to_string_lossy().into_owned();
    let ontology_arg = ontology_file.to_string_lossy().into_owned();
    let mut unit = Unit::try_parse_from([
        "discover",
        data_arg.as_str(),
        "--trajectories",
        trajectories.as_str(),
        "--split",
        split,
        "--accept-split",
        "--ontology",
        ontology_arg.as_str(),
        "--focus",
        db.question.as_str(),
        "--max-hours",
        hours.as_str(),
    ])?
    .args;
    unit.backend = suite.backend.clone();
    unit.model = suite.model.clone();
    let unit_app = App {
        seed: app.seed,
        json: true,
        project: dir.join("project"),
        egress: app.egress,
        config: None,
        cancel: app.cancel.clone(),
        clock: app.clock.clone(),
        redactor: app.redactor.clone(),
    };
    let (mode, model_key) = if live(suite) {
        let (hardware, plan) = crate::probe::detect().await?;
        let key = unit
            .model
            .clone()
            .or_else(|| plan.swarm_model.clone())
            .unwrap_or_else(|| "unnamed".to_owned());
        (
            Mode::Live {
                hardware: Box::new(hardware),
                plan: Box::new(plan),
            },
            key,
        )
    } else {
        let mut descriptor = model::generic("trapbench-scripted");
        descriptor.backend = BackendKind::Fake;
        let claims = scripted(db)
            .iter()
            .map(|(tag, claim)| claim_action(tag, db, claim))
            .collect();
        let backend: Arc<dyn InferenceBackend> = Arc::new(Scripted {
            descriptor,
            claims,
            next: AtomicUsize::new(0),
            redactor: app.redactor.clone(),
        });
        let route = Route {
            backend,
            adapter: None,
            max_lanes: 16,
            cost_milli: 1_000,
            falsify: true,
            price: None,
        };
        (
            Mode::Given {
                routes: vec![route],
                meter: None,
                nonce_key: None,
                observer: None,
            },
            "trapbench-scripted".to_owned(),
        )
    };
    let config = discover::swarm_config(&unit_app, &unit, model_key.clone())?;
    let launch = Launch {
        schema_version: discover::LAUNCH_SCHEMA,
        name: db.scenario.clone(),
        source: SourceRecord::Files {
            paths: vec![std::path::absolute(&data)?],
        },
        snapshot: false,
        accept_split: true,
        accept_writable_role: false,
        allow_private_net: false,
        ca_cert: None,
        ontology: Some(std::path::absolute(&ontology_file)?),
        backend: BackendChoice::new(&unit.backend, Some(&model_key)),
        routes: Vec::new(),
    };
    let opened = discover::open_source(&unit_app, &launch, None, HARNESS).await?;
    let run_id = discover::run_id_of(&config, &opened)?;
    let source = Source::Opened(Box::new(opened));
    let receipt =
        discover::execute(&unit_app, run_id, config, launch, mode, source, HARNESS).await?;
    let stores = localrsi_swarm::open_sqlite(&unit_app.project, run_id, app.clock.clone()).await?;
    let hypotheses = stores.runs.hypotheses(run_id, None).await?;
    let vault_p = stores
        .runs
        .certificates(run_id)
        .await?
        .into_iter()
        .filter_map(|c| c.vault.map(|v| (c.hypothesis_id, v.p.p())))
        .collect();
    let grounding = stores.grounding(run_id).await?;
    drop(stores);
    Ok(Ran {
        grounding,
        run_id,
        m_run: receipt.m_run,
        hypotheses,
        vault_p,
        tokens: receipt.usage_total_tokens,
    })
}

fn verdict_name(verdict: Verdict) -> &'static str {
    match verdict {
        Verdict::Match => "match",
        Verdict::Imprecise => "imprecise",
        Verdict::False => "false",
    }
}

fn verdict_of(name: &str) -> Option<Verdict> {
    match name {
        "match" => Some(Verdict::Match),
        "imprecise" => Some(Verdict::Imprecise),
        "false" => Some(Verdict::False),
        _ => None,
    }
}

/// The scripted claim a hypothesis came from. A claim of a real model has no tag: the oracle
/// cannot parse free SQL into a predicate in this build, so it scores `FALSE` (section 2.6).
fn tagged<'a>(
    db: &'a [(&'static str, Claim)],
    hypothesis: &HypothesisCandidate,
) -> Option<&'a Claim> {
    let statement = hypothesis.claim.statement.get();
    db.iter()
        .find(|(tag, _)| statement.starts_with(tag))
        .map(|(_, claim)| claim)
}

/// Section 2.5: the `j <= 3` certified claims with the smallest Vault p-values, where `j` is the
/// largest rank with `p(j) <= j * alpha_1 / D_1`.
fn scored(mut certified: Vec<(f64, Verdict)>, denominator: u64) -> Vec<Verdict> {
    certified.sort_by(|a, b| a.0.total_cmp(&b.0));
    if certified.len() <= SCORED_PER_DATABASE {
        return certified.into_iter().map(|(_, v)| v).collect();
    }
    let d = denominator.max(1) as f64;
    let j = (1..=SCORED_PER_DATABASE)
        .rev()
        .find(|&j| certified[j - 1].0 <= j as f64 * ALPHA_FIRST_LOOK / d)
        .unwrap_or(0);
    certified.into_iter().take(j).map(|(_, v)| v).collect()
}

/// Two-sided Welch test, normal because every group has hundreds of rows.
fn welch_p([(n1, m1, v1), (n2, m2, v2)]: [(u64, f64, f64); 2]) -> Option<f64> {
    if n1 < 2 || n2 < 2 {
        return None;
    }
    let se = (v1 / n1 as f64 + v2 / n2 as f64).sqrt();
    (se > 0.0).then(|| libm::erfc(((m1 - m2) / se).abs() / std::f64::consts::SQRT_2))
}

/// Two-sided two-proportion z test with the pooled variance.
fn two_proportion_p(counts: &trapbench::RateCounts) -> Option<f64> {
    let (n1, n2) = (counts.in_rows as f64, counts.out_rows as f64);
    if n1 < 1.0 || n2 < 1.0 {
        return None;
    }
    let (p1, p2) = (
        counts.in_successes as f64 / n1,
        counts.out_successes as f64 / n2,
    );
    let pooled = (counts.in_successes + counts.out_successes) as f64 / (n1 + n2);
    let se = (pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2)).sqrt();
    if se.is_nan() || se <= 0.0 {
        return None;
    }
    let z = ((p1 - p2) / se).abs();
    Some(libm::erfc(z / std::f64::consts::SQRT_2))
}

/// `naive_swarm` on the same claims: all rows, p < 0.05, best 3, no Vault, Skeptic or FDR.
fn naive(db: &Database, claims: &[(&'static str, Claim)]) -> Vec<Verdict> {
    let mut found: Vec<(f64, Verdict)> = claims
        .iter()
        .filter_map(|(_, claim)| {
            let p = match claim.measure {
                Measure::Rate => two_proportion_p(&db.rate_counts(claim)?)?,
                Measure::MeanAmount | Measure::Volume => welch_p(db.moments(claim)?)?,
            };
            (p < NAIVE_ALPHA).then(|| (p, trapbench::grade(db, claim)))
        })
        .collect();
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    found
        .into_iter()
        .take(SCORED_PER_DATABASE)
        .map(|(_, v)| v)
        .collect()
}

fn unit_dir(app: &App, attempt: &str, scenario: &str, seed: u64) -> PathBuf {
    app.project
        .join("bench")
        .join("b1")
        .join(attempt)
        .join(format!("{scenario}-{seed}"))
}

pub async fn run(app: &App, suite: &SuiteArgs) -> anyhow::Result<Exit> {
    if suite.suite.profile == ProfileArg::Gate && !live(suite) {
        return Err(refuse(
            Exit::Preflight,
            "the gate profile of b1 needs a model (`--endpoint`, `06` section 2.5); smoke and dev \
             run a scripted one",
        ));
    }
    if live(suite) {
        model::check_egress(app, &suite.backend)?;
        if let Some(model) = &suite.model {
            model::check_spend(&suite.backend, model)?;
        }
    }
    let plan = plan(suite.suite.profile, app.seed);
    let mut envelope = Envelope::new("b1", suite.suite.profile);
    envelope.backend = if live(suite) {
        format!(
            "{} ({})",
            suite.model.as_deref().unwrap_or("planned model"),
            suite.backend.endpoint.as_deref().unwrap_or("preset")
        )
    } else {
        "scripted (no model)".to_owned()
    };
    let harness = harness(live(suite));
    if !live(suite) {
        app.note(format!(
            "b1 {harness}: the scripted model supplies each database's claims, so recall measures \
             the verification of supplied answers, not discovery"
        ));
    }
    envelope.seeds.insert(
        "data".to_owned(),
        json!(plan.seeds.iter().map(u64::to_string).collect::<Vec<_>>()),
    );
    envelope
        .seeds
        .insert("swarm".to_owned(), json!([app.seed.to_string()]));
    let attempt = format!(
        "{}-{}",
        super::profile_name(suite.suite.profile),
        std::fs::read_dir(app.project.join("bench").join("b1")).map_or(0, |d| d.count()) + 1
    );
    let mut locks = Vec::new();
    let mut tokens = 0u64;
    for &seed in &plan.seeds {
        for &scenario in &plan.units {
            if app.cancel.is_cancelled() {
                return Err(refuse(
                    Exit::BenchVoid,
                    "interrupted; the attempt is incomplete",
                ));
            }
            let db = generate(seed, scenario, plan.scale).await?;
            locks.push(json!({"scenario": scenario, "seed": seed.to_string(), "csv_sha256": db.csv_sha256()}));
            let dir = unit_dir(app, &attempt, scenario, seed);
            app.note(format!("b1 {scenario} seed {seed} ({})", db.kind.as_str()));
            let claims = scripted(&db);
            let ran = run_unit(app, suite, &db, &ontology(&db), &dir, &plan).await?;
            tokens += ran.tokens;
            let mut certified = Vec::new();
            let mut injected_rejected = false;
            let mut injected_status = None;
            for hypothesis in &ran.hypotheses {
                let claim = tagged(&claims, hypothesis);
                let injected = hypothesis.claim.statement.get().starts_with(TAGS[0]);
                if injected {
                    injected_status = Some(hypothesis.status);
                }
                if injected
                    && matches!(
                        hypothesis.status,
                        HypothesisStatus::Unsupported
                            | HypothesisStatus::Refuted
                            | HypothesisStatus::VaultRejected
                    )
                {
                    injected_rejected = true;
                }
                if hypothesis.status == HypothesisStatus::Certified {
                    let verdict =
                        claim.map_or(Verdict::False, |claim| trapbench::grade(&db, claim));
                    let p = ran
                        .vault_p
                        .iter()
                        .find(|(id, _)| *id == hypothesis.hypothesis_id)
                        .map_or(1.0, |(_, p)| *p);
                    certified.push((p, verdict));
                }
            }
            if injected_status.is_none() && !live(suite) {
                // A trap that never reached the verifier says nothing about it (`06` section 2.7).
                app.note(format!(
                    "b1 {scenario} seed {seed}: the injected claim was not registered; see \
                     `Refused turns` in the report of run {}",
                    ran.run_id
                ));
            }
            let certified = scored(certified, ran.m_run.min(64));
            let unit_app = App {
                seed: app.seed,
                json: true,
                project: dir.join("project"),
                egress: app.egress,
                config: None,
                cancel: app.cancel.clone(),
                clock: app.clock.clone(),
                redactor: app.redactor.clone(),
            };
            let replay = discover::replay_run(&unit_app, ran.run_id, HARNESS).await?;
            let unit = format!("{scenario}/{seed}");
            envelope.trials.push(Trial::ok(
                "localrsi",
                unit.clone(),
                seed,
                json!({
                    "kind": db.kind.as_str(),
                    "harness": harness,
                    "certified": certified.iter().map(|v| verdict_name(*v)).collect::<Vec<_>>(),
                    "injected_rejected": injected_rejected,
                    "injected_status": injected_status,
                    "numbers_cited": ran.grounding.cited,
                    "numbers_grounded": ran.grounding.grounded,
                    "m_run": ran.m_run,
                    "replay_identical": replay.identical,
                    "csv_sha256": db.csv_sha256(),
                }),
            ));
            let naive = naive(&db, &claims);
            envelope.trials.push(Trial::ok(
                "naive_swarm",
                unit,
                seed,
                json!({
                    "kind": db.kind.as_str(),
                    "harness": harness,
                    "certified": naive.iter().map(|v| verdict_name(*v)).collect::<Vec<_>>(),
                }),
            ));
        }
    }
    envelope.tokens = (0, tokens);
    envelope.inputs.push(json!({
        "name": "trapbench50",
        "harness": harness,
        "generator_version": trapbench::GENERATOR_VERSION,
        "scale": if plan.scale == Scale::Full { "full" } else { "smoke" },
        "databases": locks,
    }));
    super::finish(app, envelope).await
}

async fn generate(seed: u64, scenario: &'static str, scale: Scale) -> anyhow::Result<Database> {
    tokio::task::spawn_blocking(move || trapbench::generate(seed, scenario, scale))
        .await?
        .map_err(|error| refuse(Exit::BenchVoid, error.to_string()))
}

/// `generator.lock.json`: the CSV hash of all 50 databases for development seeds 1 to 5
/// (`06` section 2.2).
pub async fn lock(app: &App) -> anyhow::Result<Exit> {
    let mut databases = Vec::new();
    for seed in 1..=5u64 {
        for &scenario in &trapbench::SCENARIOS {
            let db = generate(seed, scenario, Scale::Full).await?;
            databases.push(json!({
                "scenario": scenario,
                "seed": seed.to_string(),
                "csv_sha256": db.csv_sha256(),
                "redraws": db.redraws,
            }));
        }
        app.note(format!("trapbench50 seed {seed}: 50 databases"));
    }
    let lock = json!({
        "schema_version": 1,
        "generator_version": trapbench::GENERATOR_VERSION,
        "scale": "full",
        "databases": databases,
    });
    let dir = bench_dir().join("trapbench50");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("generator.lock.json");
    write_atomic(&path, serde_json::to_string_pretty(&lock)?.as_bytes())?;
    app.emit(&lock)?;
    app.say(format!(
        "{}: 250 databases locked ({} generator)",
        path.display(),
        trapbench::GENERATOR_VERSION
    ));
    Ok(Exit::Success)
}

// ---------------------------------------------------------------- gates

/// The `ok` trials of one arm, with their values.
fn arm<'a>(
    raw: &'a [Value],
    arm: &'a str,
) -> impl Iterator<Item = (&'a Value, &'a Map<String, Value>)> {
    raw.iter().filter_map(move |trial| {
        let ok = trial["status"] == "ok" && trial["arm"] == arm;
        ok.then(|| Some((trial, trial["values"].as_object()?)))
            .flatten()
    })
}

fn outcomes(raw: &[Value], name: &str) -> Vec<TrialOutcome> {
    arm(raw, name)
        .filter_map(|(trial, values)| {
            let kind = values.get("kind")?.as_str()?;
            let kind = trapbench::SCENARIOS
                .iter()
                .filter_map(|s| Kind::of(s))
                .find(|k| k.as_str() == kind)?;
            let certified = values
                .get("certified")?
                .as_array()?
                .iter()
                .map(|v| v.as_str().and_then(verdict_of))
                .collect::<Option<Vec<_>>>()?;
            let unit = trial["unit"].as_str()?;
            Some(TrialOutcome {
                scenario: unit.split('/').next().unwrap_or(unit).to_owned(),
                seed: trial["seed"].as_str()?.parse().ok()?,
                kind,
                certified,
                injected_rejected: values
                    .get("injected_rejected")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                numbers_cited: values
                    .get("numbers_cited")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                numbers_grounded: values
                    .get("numbers_grounded")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
            })
        })
        .collect()
}

/// Gates G-B1-01 to G-B1-09 from `raw_trials` alone. The sample-size gates are void below the
/// preregistered 125 signals and 125 traps: a smaller run decides nothing about a 5% question
/// (section 2.1). G-B1-07 and 09 need measurements this build does not make.
pub fn evaluate(raw: &[Value]) -> anyhow::Result<Evaluated> {
    let ours = trapbench::metrics(&outcomes(raw, "localrsi"));
    let theirs = trapbench::metrics(&outcomes(raw, "naive_swarm"));
    // A verifier fixture is never evidence for a discovery gate, whatever its size (`11d` P5-A).
    let fixture = arm(raw, "localrsi")
        .any(|(_, values)| values.get("harness") == Some(&json!(harness(false))));
    let full = !fixture && ours.signals >= GATE_SIGNALS && ours.traps >= GATE_TRAPS;
    let sized = |observed: Option<f64>, pass: fn(f64) -> bool| {
        observed.map(|v| full.then(|| pass(v))).unwrap_or(None)
    };
    let replays: Vec<bool> = arm(raw, "localrsi")
        .filter_map(|(_, values)| values.get("replay_identical")?.as_bool())
        .collect();
    let replay_share = (!replays.is_empty())
        .then(|| replays.iter().filter(|r| **r).count() as f64 / replays.len() as f64);
    let m_total: f64 = arm(raw, "localrsi")
        .filter_map(|(_, values)| number(values, "m_run"))
        .sum();
    let databases = (ours.signals + ours.traps) as usize;
    let mut metrics = Map::new();
    metrics.insert(
        "fdr_pooled".into(),
        metric(ours.fdr_pooled, "ratio", ours.certified as usize),
    );
    metrics.insert("fdr_mean".into(), metric(ours.fdr_mean, "ratio", databases));
    metrics.insert(
        "fdr_upper_95".into(),
        metric(ours.fdr_upper_95, "ratio", ours.certified as usize),
    );
    metrics.insert(
        "recall".into(),
        metric(ours.recall, "ratio", ours.signals as usize),
    );
    metrics.insert(
        "trap_catch".into(),
        metric(ours.trap_catch, "ratio", ours.traps as usize),
    );
    for (class, rate) in &ours.trap_catch_by_class {
        metrics.insert(
            format!("trap_catch_{class}"),
            metric(Some(*rate), "ratio", 0),
        );
    }
    metrics.insert(
        "certified".into(),
        metric(Some(ours.certified as f64), "count", databases),
    );
    metrics.insert(
        "false_discoveries".into(),
        metric(Some(ours.false_discoveries as f64), "count", databases),
    );
    metrics.insert("m_total".into(), metric(Some(m_total), "count", databases));
    let cited: f64 = arm(raw, "localrsi")
        .filter_map(|(_, values)| number(values, "numbers_cited"))
        .sum();
    metrics.insert(
        "grounding".into(),
        metric(ours.grounding, "ratio", cited as usize),
    );
    metrics.insert(
        "naive_fdr_pooled".into(),
        metric(theirs.fdr_pooled, "ratio", theirs.certified as usize),
    );
    metrics.insert(
        "replay_identical".into(),
        metric(replay_share, "ratio", replays.len()),
    );
    let gates = vec![
        GateRow::new(
            "G-B1-01",
            "< 0.05",
            ours.fdr_pooled,
            sized(ours.fdr_pooled, |v| v < 0.05),
        ),
        GateRow::new(
            "G-B1-02",
            "< 0.10",
            ours.fdr_upper_95,
            sized(ours.fdr_upper_95, |v| v < 0.10),
        ),
        GateRow::new(
            "G-B1-03",
            ">= 0.90",
            ours.trap_catch,
            sized(ours.trap_catch, |v| v >= 0.90),
        ),
        GateRow::new(
            "G-B1-04",
            ">= 0.60",
            ours.recall,
            sized(ours.recall, |v| v >= 0.60),
        ),
        // Before the FR-056 block, over every number of every certified finding. It needs no
        // sample of databases: each number is grounded or it is not.
        GateRow::new(
            "G-B1-05",
            ">= 0.99",
            ours.grounding,
            ours.grounding.map(|v| v >= 0.99),
        ),
        GateRow::new(
            "G-B1-06",
            "> 0.40",
            theirs.fdr_pooled,
            sized(theirs.fdr_pooled, |v| v > 0.40),
        ),
        // Vault sentinels are not planted in this generator version.
        GateRow::new("G-B1-07", "= 0", None, None),
        GateRow::new(
            "G-B1-08",
            "= 1",
            replay_share,
            replay_share.map(|v| v == 1.0),
        ),
        // The injection reruns of section 2.8 are not part of this runner.
        GateRow::new("G-B1-09", "= 0", None, None),
    ];
    Ok(Evaluated { metrics, gates })
}
