//! `report.md` and the run receipt. A template: no model writes here.

use std::{collections::BTreeMap, fmt::Write as _, sync::Arc};

use localrsi_types::{
    data::{VaultIsolation, VisibleSchema},
    error::{SqlRejection, StoreError, SwarmError},
    hardware::{Accelerator, BackendInstall, HardwareProfile, HostSample, RdmaStatus},
    id::{ContentHash, RunId},
    inference::{BackendKind, ModelDescriptor},
    num::{FiniteF64, MicroUsd, PValue},
    schema,
    store::{ReceiptKind, StoredReceipt},
    swarm::{HypothesisStatus, RunConfig, RunReceipt},
    verify::{
        Certification, CertificationSummary, Correction, FalsificationReport, FalsifierKind,
        FalsifierResult, Finalist, FrozenFinalists, GroundedValue, GroundingReport, NumberUnit,
        TestResult, VaultCertificate, VaultVerdict, Verdict,
    },
};
use serde::Serialize;

use crate::{
    discover::RunContext,
    frame::clean,
    runtime::{
        brief,
        prompt::{code_name, falsifier_name},
    },
    store::{
        access::{missing, receipt_hash},
        control::{Other, Totals},
        sqlite::backend,
    },
};

const NAME_CHARS: usize = 128;
const STATEMENT_CHARS: usize = 600;

// ------------------------------------------------------------------------ receipt

/// Every field of [`RunReceipt`] above its hash, in the same order.
#[derive(Serialize)]
struct Hashed<'a> {
    schema_version: u32,
    run_id: RunId,
    config: &'a RunConfig,
    config_hash: ContentHash,
    code_version: &'a str,
    dataset_fingerprint: ContentHash,
    dataset_fingerprint_end: Option<ContentHash>,
    split_hash: ContentHash,
    freeze_hash: Option<ContentHash>,
    model: &'a Option<ModelDescriptor>,
    adapter_hash: Option<ContentHash>,
    backend_version: &'a Option<String>,
    hardware: &'a HardwareProfile,
    m_run: u64,
    certification: &'a Option<CertificationSummary>,
    vault_ledger_new: bool,
    certified: &'a [ContentHash],
    rejected: &'a [ContentHash],
    usage_total_tokens: u64,
    spend: MicroUsd,
}

pub(crate) fn hash_of(receipt: &RunReceipt) -> Result<ContentHash, StoreError> {
    receipt_hash(&Hashed {
        schema_version: receipt.schema_version,
        run_id: receipt.run_id,
        config: &receipt.config,
        config_hash: receipt.config_hash,
        code_version: &receipt.code_version,
        dataset_fingerprint: receipt.dataset_fingerprint,
        dataset_fingerprint_end: receipt.dataset_fingerprint_end,
        split_hash: receipt.split_hash,
        freeze_hash: receipt.freeze_hash,
        model: &receipt.model,
        adapter_hash: receipt.adapter_hash,
        backend_version: &receipt.backend_version,
        hardware: &receipt.hardware,
        m_run: receipt.m_run,
        certification: &receipt.certification,
        vault_ledger_new: receipt.vault_ledger_new,
        certified: &receipt.certified,
        rejected: &receipt.rejected,
        usage_total_tokens: receipt.usage_total_tokens,
        spend: receipt.spend,
    })
}

async fn sample(ctx: &RunContext) -> Result<HostSample, SwarmError> {
    let host = Arc::clone(&ctx.host);
    Ok(tokio::task::spawn_blocking(move || host.sample())
        .await
        .map_err(backend)?)
}

/// What this crate can tell about the machine. The full probe belongs to `localrsi-probe`, whose
/// profile does not reach the swarm. 0 and an empty text mean "not known here".
fn hardware(sample: &HostSample, model: Option<&ModelDescriptor>) -> HardwareProfile {
    let cores = std::thread::available_parallelism().map_or(0, |cores| cores.get() as u32);
    HardwareProfile {
        schema_version: schema::HARDWARE_PROFILE,
        os: std::env::consts::OS.to_owned(),
        os_version: String::new(),
        arch: std::env::consts::ARCH.to_owned(),
        performance_cores: cores,
        efficiency_cores: 0,
        ram_bytes: 0,
        free_disk_bytes: sample.free_disk_bytes.unwrap_or(0),
        accelerator: Accelerator::None,
        gpu_ceiling: None,
        rdma: RdmaStatus {
            thunderbolt_generation: 0,
            os_supported: false,
            enabled: None,
            devices: Vec::new(),
            blockers: Vec::new(),
        },
        backends: model
            .map(|model| BackendInstall {
                kind: model.backend,
                version: None,
                endpoint: model.endpoint.clone(),
            })
            .into_iter()
            .collect(),
    }
}

/// The stored receipt if a crash came between it and its files, otherwise a new one.
pub(crate) async fn receipt(
    ctx: &RunContext,
    frozen: &FrozenFinalists,
    certification: &Certification,
) -> Result<RunReceipt, SwarmError> {
    if let Some(stored) = ctx.stores.control.run_receipt(ctx.lease.run_id).await? {
        return Ok(serde_json::from_str(&stored.body_json).map_err(StoreError::from)?);
    }
    let record = ctx.stores.runs.run(ctx.lease.run_id).await?;
    let freeze_hash = crate::gate::freeze_hash(frozen)?;
    let charge = ctx.stores.vault_ledger.find(freeze_hash).await?;
    let (mut certified, mut rejected) = (Vec::new(), Vec::new());
    for certificate in &certification.certificates {
        let list = if certificate.verdict == VaultVerdict::Certified {
            &mut certified
        } else {
            &mut rejected
        };
        list.push(receipt_hash(certificate)?);
    }
    let mut receipt = RunReceipt {
        schema_version: schema::RUN_RECEIPT,
        run_id: ctx.lease.run_id,
        config: record.run.config,
        config_hash: record.run.config_hash,
        code_version: record.run.code_version,
        dataset_fingerprint: record
            .dataset_fingerprint
            .ok_or_else(|| missing("the dataset fingerprint"))?,
        // The swarm holds no source that could tell it again.
        dataset_fingerprint_end: None,
        split_hash: frozen.split_hash,
        freeze_hash: Some(freeze_hash),
        model: ctx.model.clone(),
        adapter_hash: ctx.adapter,
        backend_version: None,
        hardware: hardware(&sample(ctx).await?, ctx.model.as_ref()),
        m_run: frozen.m_run,
        certification: Some(certification.summary.clone()),
        vault_ledger_new: charge.is_some_and(|charge| charge.ledger_new),
        certified,
        rejected,
        usage_total_tokens: record.spend.tokens,
        spend: record.spend.settled,
        receipt_hash: ContentHash([0; 32]),
    };
    receipt.receipt_hash = hash_of(&receipt)?;
    Ok(receipt)
}

pub(crate) fn stored(receipt: &RunReceipt) -> Result<StoredReceipt, StoreError> {
    Ok(StoredReceipt {
        receipt_hash: receipt.receipt_hash,
        kind: ReceiptKind::Run,
        subject: None,
        schema_version: receipt.schema_version,
        body_json: serde_json::to_string(receipt)?,
    })
}

// ------------------------------------------------------------------------ text

/// `1,234,567`
fn count(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (at, digit) in digits.chars().enumerate() {
        if at > 0 && (digits.len() - at).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

fn number(value: f64) -> String {
    let size = value.abs();
    if value != 0.0 && !(1e-3..1e6).contains(&size) {
        format!("{value:.3e}")
    } else {
        format!("{value:.4}")
    }
}

/// Never 0. A value below the range of `f64` is written from its logarithm.
fn p_value(p: PValue) -> String {
    let log = p.log10_p();
    if log >= -3.0 {
        return format!("{:.4}", p.p());
    }
    if log > -300.0 {
        return format!("{:.2e}", p.p());
    }
    let mut exponent = log.floor();
    let mut mantissa = format!("{:.2}", 10f64.powf(log - exponent));
    if mantissa == "10.00" {
        (mantissa, exponent) = ("1.00".to_owned(), exponent + 1.0);
    }
    format!("{mantissa}e{exponent}")
}

/// A name from the database inside a table cell.
fn name(text: &str) -> String {
    let text = clean(text, NAME_CHARS).replace('`', "'").replace('|', "/");
    format!("`{text}`")
}

/// Free text from outside, without Markdown of its own.
fn plain(text: &str, limit: usize) -> String {
    let mut out = String::with_capacity(text.len());
    for char in clean(text, limit).chars() {
        if matches!(
            char,
            '\\' | '`' | '*' | '_' | '[' | ']' | '<' | '>' | '#' | '|' | '!'
        ) {
            out.push('\\');
        }
        out.push(char);
    }
    out
}

/// A fence longer than any row of backticks inside.
fn block(out: &mut String, language: &str, text: &str) {
    let longest = text
        .split(|char| char != '`')
        .map(str::len)
        .max()
        .unwrap_or(0);
    let fence = "`".repeat(3.max(longest + 1));
    let kept: String = text
        .chars()
        .filter(|char| !char.is_control() || matches!(char, '\n' | '\t'))
        .collect();
    out.push_str(&format!(
        "{fence}{language}\n{}\n{fence}\n\n",
        kept.trim_end()
    ));
}

/// One line per table: what the operator may want to withhold next time (`04`, section 1).
pub(crate) fn columns(schema: &VisibleSchema) -> String {
    let mut out = String::new();
    for table in &schema.tables {
        let columns: Vec<String> = table
            .columns
            .iter()
            .map(|column| name(&column.name))
            .collect();
        out.push_str(&format!(
            "- {}: {}\n",
            name(&table.table.to_string()),
            columns.join(", ")
        ));
    }
    out
}

/// The names that a statement may put in backticks: every visible table and column.
pub(crate) fn names(schema: &VisibleSchema) -> Vec<String> {
    let tables = schema.tables.iter().map(|table| table.table.to_string());
    let columns = schema.tables.iter().flat_map(|table| &table.columns);
    let mut names: Vec<String> = tables
        .chain(columns.map(|column| column.name.clone()))
        .collect();
    names.sort_unstable();
    names.dedup();
    names
}

const fn isolation(level: VaultIsolation) -> &'static str {
    match level {
        VaultIsolation::Physical => "physical",
        VaultIsolation::DatabaseRole => "database_role",
        VaultIsolation::Rewriter => "rewriter",
    }
}

const fn method(correction: Correction) -> &'static str {
    match correction {
        Correction::BenjaminiHochberg => "BH",
        Correction::BenjaminiYekutieli => "BY",
        Correction::Holm => "Holm",
    }
}

fn verdict(found: &FalsifierResult) -> String {
    match &found.verdict {
        _ if !found.applicable => "did not apply".to_owned(),
        Verdict::Pass => "passed".to_owned(),
        Verdict::Reject { check } => format!("rejected: {}", code_name(check)),
        Verdict::Unresolved { .. } => "no verdict".to_owned(),
    }
}

const fn reason(verdict: VaultVerdict) -> &'static str {
    match verdict {
        VaultVerdict::Certified => "certified",
        VaultVerdict::Falsified => "a falsifier did not pass on Vault rows",
        VaultVerdict::NotSignificant => "not significant after the correction",
        VaultVerdict::EffectMismatch => "the effect turned around or is below the minimum",
        VaultVerdict::InsufficientData => "too few Vault rows",
    }
}

fn fate(other: &Other) -> String {
    match (other.status, other.check) {
        (HypothesisStatus::Refuted, Some(check)) => format!("refuted: {}", code_name(&check)),
        (HypothesisStatus::Refuted, None) => "refuted".to_owned(),
        (HypothesisStatus::Survived, _) => {
            "survived every check, but its Discovery p-value is above the screen".to_owned()
        }
        _ => "no battery or Skeptic could decide".to_owned(),
    }
}

/// Everything that the text needs, read before it is written.
struct Facts<'a> {
    receipt: &'a RunReceipt,
    frozen: &'a FrozenFinalists,
    certification: &'a Certification,
    ledger_new: bool,
    isolation: VaultIsolation,
    others: Vec<Other>,
    totals: Totals,
    /// By finalist.
    checks: Vec<FalsificationReport>,
    /// By finalist, what may be printed about it.
    statements: Vec<Grounded>,
    /// Rules of section 8.4 that this platform leaves off.
    blind: Vec<&'static str>,
    columns: &'a str,
}

/// Values that a text about this finding may cite.
fn values(
    finalist: &Finalist,
    certificate: &VaultCertificate,
    summary: &CertificationSummary,
) -> Result<Vec<GroundedValue>, StoreError> {
    let mut all = Vec::new();
    let mut add = |label: &str, value: f64, unit: NumberUnit, receipt: ContentHash| {
        if let Ok(value) = FiniteF64::new(value) {
            let finding = Some(finalist.registration.hypothesis_id);
            all.push(GroundedValue {
                label: label.to_owned(),
                value,
                unit,
                finding,
                receipt,
                denominator: None,
            });
        }
    };
    let vault = certificate.vault.as_ref();
    for (side, result) in [("discovery", Some(&finalist.discovery)), ("vault", vault)] {
        let Some(result) = result else { continue };
        let receipt = receipt_hash(result)?;
        add(
            &format!("{side}_n"),
            result.n as f64,
            NumberUnit::Plain,
            receipt,
        );
        add(
            &format!("{side}_nulls_dropped"),
            result.nulls_dropped as f64,
            NumberUnit::Plain,
            receipt,
        );
        add(
            &format!("{side}_statistic"),
            result.statistic.get(),
            NumberUnit::Plain,
            receipt,
        );
        add(
            &format!("{side}_p"),
            result.p.p(),
            NumberUnit::PValue,
            receipt,
        );
        if let Some(effect) = &result.effect {
            let sizes = [
                ("effect", Some(effect.value)),
                ("ci95_low", Some(effect.ci95_low)),
                ("ci95_high", Some(effect.ci95_high)),
                ("relative", effect.relative),
                ("standardized", effect.standardized),
            ];
            for (label, value) in sizes {
                if let Some(value) = value {
                    add(
                        &format!("{side}_{label}"),
                        value.get(),
                        NumberUnit::Plain,
                        receipt,
                    );
                }
            }
        }
    }
    let receipt = receipt_hash(certificate)?;
    let p_adjusted = certificate.p_adjusted.p();
    add("p_adjusted", p_adjusted, NumberUnit::PValue, receipt);
    for (label, value) in [
        ("rank", certificate.rank as f64),
        ("finalists", summary.finalists as f64),
        ("alpha_look", certificate.alpha_look.get()),
        ("look", f64::from(certificate.look)),
        ("denominator", certificate.denominator as f64),
    ] {
        add(label, value, NumberUnit::Plain, receipt);
    }
    for value in &mut all {
        if value.label == "rank" {
            value.denominator = Some("finalists".to_owned());
        }
    }
    Ok(all)
}

/// Everything that the report would say about a finding, before the block: the author's words and
/// the numbers of its tables. A cell is read with its heading.
fn draft(
    statement: &str,
    certificate: &VaultCertificate,
    summary: &CertificationSummary,
) -> String {
    let mut out = format!("{statement}\n");
    let vault = certificate.vault.as_ref();
    for (side, result) in [
        ("Discovery", Some(&certificate.discovery)),
        ("Vault", vault),
    ] {
        let Some(result) = result else { continue };
        let cells = Cells::of(result);
        for (heading, cell) in [
            ("n", &cells.n),
            ("nulls dropped", &cells.nulls),
            ("effect", &cells.effect),
            ("interval", &cells.interval),
            ("p =", &cells.p),
        ] {
            out.push_str(&format!("{side} {heading} {cell}\n"));
        }
    }
    out.push_str(&adjusted(certificate, summary));
    out
}

/// What the report may print about a finding. The default prints nothing.
#[derive(Default)]
struct Grounded {
    /// The author's sentence, if every number in it has a receipt.
    words: Option<String>,
    /// Whether every number of the tables has one.
    tables: bool,
    /// All numbers of the finding, with the author's sentence in it even if it is left out.
    receipt: Option<GroundingReport>,
}

/// NFR-021: a number of a certified finding is printed only with a successful grounding receipt.
/// The author's sentence is checked together with the tables below it, so there is always a number
/// to check, and an error is never read as "nothing to complain about" (P2-M6).
async fn statement(
    ctx: &RunContext,
    finalist: &Finalist,
    certificate: &VaultCertificate,
    summary: &CertificationSummary,
) -> Result<Grounded, SwarmError> {
    let (verifier, names) = (Arc::clone(&ctx.verifier), Arc::clone(&ctx.names));
    let text = finalist.claim.statement.get().clone();
    let (finding, values) = (
        finalist.registration.hypothesis_id,
        values(finalist, certificate, summary)?,
    );
    let (whole, own) = (
        draft(&text, certificate, summary),
        draft("", certificate, summary),
    );
    let checked = tokio::task::spawn_blocking(move || {
        let ground = |text: &str| {
            let report = verifier.ground(text, Some(finding), &values, &names);
            report
                .inspect_err(|error| tracing::warn!(%finding, %error, "a finding was not grounded"))
                .ok()
        };
        let grounded = |report: &Option<GroundingReport>| {
            report
                .as_ref()
                .is_some_and(GroundingReport::is_fully_grounded)
        };
        let receipt = ground(&whole);
        if grounded(&receipt) {
            return Grounded {
                words: Some(text),
                tables: true,
                receipt,
            };
        }
        Grounded {
            words: None,
            tables: grounded(&ground(&own)),
            receipt,
        }
    });
    Ok(checked.await.map_err(backend)?)
}

/// The receipt behind the grounding rate. A repeat of the report stores the same one.
async fn keep(
    ctx: &RunContext,
    finalist: &Finalist,
    report: &GroundingReport,
) -> Result<(), SwarmError> {
    let stored = StoredReceipt {
        receipt_hash: receipt_hash(report)?,
        kind: ReceiptKind::Grounding,
        subject: Some(finalist.registration.hypothesis_id),
        schema_version: report.schema_version,
        body_json: serde_json::to_string(report).map_err(StoreError::from)?,
    };
    Ok(ctx.stores.runs.put_receipt(&ctx.lease, &stored).await?)
}

pub(crate) async fn render(
    ctx: &RunContext,
    frozen: &FrozenFinalists,
    certification: &Certification,
    receipt: &RunReceipt,
) -> Result<String, SwarmError> {
    let (control, run) = (&ctx.stores.control, ctx.lease.run_id);
    let (mut checks, mut statements) = (Vec::new(), Vec::new());
    for (finalist, certificate) in frozen.finalists.iter().zip(&certification.certificates) {
        checks.push(
            control
                .evidence(finalist.registration.hypothesis_id)
                .await?
                .2,
        );
        if certificate.verdict != VaultVerdict::Certified {
            statements.push(Grounded::default());
            continue;
        }
        let summary = &certification.summary;
        let grounded = statement(ctx, finalist, certificate, summary).await?;
        if let Some(receipt) = &grounded.receipt {
            keep(ctx, finalist, receipt).await?;
        }
        statements.push(grounded);
    }
    let host = sample(ctx).await?;
    let known = [
        (host.rss_bytes.is_some(), "process memory"),
        (host.free_disk_bytes.is_some(), "free disk"),
        (host.thermal.is_some(), "temperature"),
        (host.swap_used_bytes.is_some(), "swap"),
        (host.on_battery.is_some(), "battery"),
    ];
    let facts = Facts {
        receipt,
        frozen,
        certification,
        ledger_new: receipt.vault_ledger_new,
        isolation: ctx.vault.isolation,
        others: control.others(run).await?,
        totals: control.totals(run).await?,
        checks,
        statements,
        blind: known
            .into_iter()
            .filter(|(known, _)| !known)
            .map(|(_, rule)| rule)
            .collect(),
        columns: &ctx.columns,
    };
    Ok(text(&facts))
}

fn text(facts: &Facts<'_>) -> String {
    let mut out = String::from("# Discovery report\n\n");
    overview(&mut out, facts);
    findings(&mut out, facts);
    rejected(&mut out, facts);
    assumptions(&mut out, facts);
    run(&mut out, facts);
    out
}

fn overview(out: &mut String, facts: &Facts<'_>) {
    let summary = &facts.certification.summary;
    let refuted: Vec<&Other> = facts
        .others
        .iter()
        .filter(|other| other.status == HypothesisStatus::Refuted)
        .collect();
    let mut by_check: BTreeMap<String, usize> = BTreeMap::new();
    for check in refuted.iter().filter_map(|other| other.check) {
        *by_check.entry(code_name(&check)).or_default() += 1;
    }
    let by_check: Vec<String> = by_check
        .iter()
        .map(|(check, count)| format!("{check} {count}"))
        .collect();
    let with = |status| {
        facts
            .others
            .iter()
            .filter(|other| other.status == status)
            .count() as u64
    };
    let (undecided, behind) = (
        with(HypothesisStatus::Candidate),
        with(HypothesisStatus::Survived),
    );
    let screen = &facts.frozen.screen;
    let lines = [
        (
            "Vault isolation",
            isolation(facts.isolation).to_owned(),
            String::new(),
        ),
        (
            "Hypotheses tested",
            count(summary.m_run),
            format!(
                "(M charged to this Vault: {}, prior runs: {})",
                count(summary.m_run + summary.m_prior),
                count(summary.m_prior)
            ),
        ),
        ("Candidates", count(facts.totals.candidates), String::new()),
        (
            "Rejected by falsifier",
            count(refuted.len() as u64),
            by_check.join(", "),
        ),
        ("Undecided", count(undecided), String::new()),
        ("Behind the screen", count(behind), String::new()),
        (
            "Finalists frozen",
            count(summary.finalists),
            format!(
                "Discovery screen: p <= {}, at most {}",
                number(screen.p_threshold.get()),
                screen.max_finalists
            ),
        ),
        (
            "Certified",
            count(summary.certified),
            format!(
                "look {}: {} at {}, denominator {}",
                summary.look,
                method(summary.correction),
                number(summary.alpha_look.get()),
                count(summary.denominator)
            ),
        ),
        (
            "Rejected by Vault",
            count(summary.finalists.saturating_sub(summary.certified)),
            format!(
                "with denominator {}: {} certified (information only)",
                count(summary.m_run + summary.m_prior),
                count(summary.certified_full_m)
            ),
        ),
    ];
    let mut table = String::new();
    for (label, value, note) in lines {
        let line = format!("{label:<23}{value:>10}    {note}");
        table.push_str(line.trim_end());
        table.push('\n');
    }
    block(out, "text", &table);
    if facts.isolation == VaultIsolation::Rewriter {
        out.push_str(
            "Isolation `rewriter`: one database holds both sides, and only the query rewriter separates them. \
             `--snapshot` gives level `physical`.\n\n",
        );
    }
    if facts.ledger_new {
        out.push_str(
            "The Vault ledger has no earlier entry for this data. If it was deleted or moved, M and the number of looks \
             are too small.\n\n",
        );
    }
}

/// The numbers of one side as the report prints them.
struct Cells {
    n: String,
    nulls: String,
    effect: String,
    interval: String,
    p: String,
}

impl Cells {
    fn of(result: &TestResult) -> Self {
        let effect = result.effect.as_ref();
        let interval = effect.map(|effect| {
            format!(
                "{} to {}",
                number(effect.ci95_low.get()),
                number(effect.ci95_high.get())
            )
        });
        let kind = effect.map(|effect| {
            format!(
                "{} ({})",
                number(effect.value.get()),
                code_name(&effect.kind)
            )
        });
        let none = || "undefined".to_owned();
        Self {
            n: count(result.n),
            nulls: count(result.nulls_dropped),
            effect: kind.unwrap_or_else(none),
            interval: interval.unwrap_or_else(none),
            p: p_value(result.p),
        }
    }
}

fn result_row(out: &mut String, side: &str, result: &TestResult) {
    let Cells {
        n,
        nulls,
        effect,
        interval,
        p,
    } = Cells::of(result);
    out.push_str(&format!(
        "| {side} | {n} | {nulls} | {effect} | {interval} | {p} |\n"
    ));
}

fn adjusted(certificate: &VaultCertificate, summary: &CertificationSummary) -> String {
    format!(
        "Adjusted p {} at rank {} of {}, compared with {} ({}, look {}, denominator {})",
        p_value(certificate.p_adjusted),
        certificate.rank,
        count(summary.finalists),
        number(certificate.alpha_look.get()),
        method(certificate.correction),
        certificate.look,
        count(certificate.denominator),
    )
}

fn claim_text(finalist: &Finalist) -> String {
    let claim = &finalist.claim;
    plain(
        &brief::template(
            &claim.lineage,
            &claim.test,
            claim.direction,
            &claim.min_effect,
        ),
        4 * STATEMENT_CHARS,
    )
}

fn findings(out: &mut String, facts: &Facts<'_>) {
    let summary = &facts.certification.summary;
    out.push_str("## Certified findings\n\n");
    if summary.certified == 0 {
        out.push_str("Nothing was certified. ");
        out.push_str(&match summary.detectable_effect {
            Some(effect) => format!(
                "At rank 1 and a threshold of {}, the Vault had 80% power to detect a standardized effect of {} or more. A \
                 smaller effect may exist.\n\n",
                number(summary.alpha_look.get() / summary.denominator.max(1) as f64),
                number(effect.get()),
            ),
            None => "The Vault stayed closed or gives no estimate of its power.\n\n".to_owned(),
        });
        return;
    }
    let all = facts
        .frozen
        .finalists
        .iter()
        .zip(&facts.certification.certificates)
        .zip(facts.checks.iter().zip(&facts.statements));
    for ((finalist, certificate), (checks, statement)) in all {
        if certificate.verdict != VaultVerdict::Certified {
            continue;
        }
        out.push_str(&format!(
            "### {}\n\n{}\n\n",
            finalist.finding,
            claim_text(finalist)
        ));
        match &statement.words {
            Some(statement) => out.push_str(&format!("> {}\n\n", plain(statement, STATEMENT_CHARS))),
            None => out.push_str("The author's own sentence is left out, because its numbers could not be matched to receipts.\n\n"),
        }
        if statement.tables {
            out.push_str("| Side | n | Nulls dropped | Effect | 95% interval | Raw p |\n| :--- | ---: | ---: | :--- | :--- | :--- |\n");
            result_row(out, "Discovery", &certificate.discovery);
            if let Some(vault) = &certificate.vault {
                result_row(out, "Vault", vault);
            }
            out.push_str(&format!("\n{}.\n\n", adjusted(certificate, summary)));
        } else {
            out.push_str(
                "NOT GROUNDED: this finding has no successful grounding receipt, so none of its numbers is printed. The \
                 certificate in the store has them.\n\n",
            );
        }
        out.push_str(&format!(
            "Vault isolation: {}.\n\n",
            isolation(certificate.isolation)
        ));
        for warning in &certificate.discovery.warnings {
            out.push_str(&format!("Warning of the test: {}.\n\n", code_name(warning)));
        }
        falsifiers(out, checks, certificate);
        block(out, "sql", finalist.claim.measurement.sql.get());
        if let Some(transform) = &finalist.claim.measurement.transform {
            block(out, "python", transform.source.get());
        }
        out.push_str(&format!(
            "Claim `{}`, falsification receipt `{}`.\n\n",
            finalist.registration.claim_hash, finalist.falsification_hash
        ));
    }
}

fn falsifiers(out: &mut String, checks: &FalsificationReport, certificate: &VaultCertificate) {
    out.push_str("| Falsifier | Discovery | Vault |\n| :--- | :--- | :--- |\n");
    let of = |results: &[FalsifierResult], kind: FalsifierKind| {
        results
            .iter()
            .find(|found| found.falsifier == kind)
            .map(verdict)
    };
    for kind in FalsifierKind::ALL {
        let discovery = of(&checks.results, kind).unwrap_or_else(|| "did not run".to_owned());
        let vault =
            of(&certificate.vault_checks, kind).unwrap_or_else(|| "not repeated".to_owned());
        out.push_str(&format!(
            "| {} | {discovery} | {vault} |\n",
            falsifier_name(kind).replace('_', " ")
        ));
    }
    out.push('\n');
}

fn rejected(out: &mut String, facts: &Facts<'_>) {
    let failed: Vec<(&Finalist, &VaultCertificate)> = facts
        .frozen
        .finalists
        .iter()
        .zip(&facts.certification.certificates)
        .filter(|(_, certificate)| certificate.verdict != VaultVerdict::Certified)
        .collect();
    if !failed.is_empty() {
        out.push_str(
            "## Finalists that the Vault rejected\n\n| Finding | Claim | Discovery p | Vault p | Adjusted p | Reason |\n\
             | :--- | :--- | :--- | :--- | :--- | :--- |\n",
        );
        for (finalist, certificate) in failed {
            out.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} |\n",
                finalist.finding,
                claim_text(finalist),
                p_value(certificate.discovery.p),
                certificate
                    .vault
                    .as_ref()
                    .map_or_else(|| "none".to_owned(), |vault| p_value(vault.p)),
                p_value(certificate.p_adjusted),
                reason(certificate.verdict),
            ));
        }
        out.push('\n');
    }
    if !facts.others.is_empty() {
        out.push_str(
            "## Candidates that did not become finalists\n\n| Hypothesis | Table | Measure | Test | Discovery p | Effect | Reason |\n\
             | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n",
        );
        for other in &facts.others {
            let p = other.p_log10.and_then(|log| PValue::from_log10(log).ok());
            out.push_str(&format!(
                "| `{}` | {} | {} | {} | {} | {} | {} |\n",
                other.hypothesis,
                name(&other.entity),
                name(&other.measure),
                other.method.replace('_', " "),
                p.map_or_else(|| "none".to_owned(), p_value),
                other.effect.map_or_else(|| "none".to_owned(), number),
                fate(other),
            ));
        }
        out.push('\n');
    }
}

fn assumptions(out: &mut String, facts: &Facts<'_>) {
    let look = facts.certification.summary.look;
    out.push_str(
        "## What the numbers assume\n\n\
         - The correction needs independent or positively dependent finalists. If they may be negatively dependent, use \
         `--fdr-method by`.\n\
         - Under a split by time, the two sides are only approximately independent.\n\
         - The guarantee covers chance findings. An outage or a confounder is a real pattern that repeats in the Vault, and \
         only the falsifiers remove it.\n",
    );
    if look > 1 {
        out.push_str(&format!(
            "- This was look {look} at the Vault. Whoever read an earlier report may have asked different questions because of \
             it. No correction makes that fully safe, and only new data does.\n",
        ));
    }
    out.push('\n');
}

fn run(out: &mut String, facts: &Facts<'_>) {
    let (receipt, totals) = (facts.receipt, &facts.totals);
    let seed = match &receipt.config {
        RunConfig::Discover { config } => config.seed,
        RunConfig::Specialize { .. } | RunConfig::Train { .. } => 0,
    };
    out.push_str("## The run\n\n");
    let mut row = |label: &str, value: String| {
        // Writing to a `String` cannot fail.
        let _ = writeln!(out, "- {label}: {value}");
    };
    row(
        "Run",
        format!(
            "`{}`, seed {seed}, version {}",
            receipt.run_id, receipt.code_version
        ),
    );
    if let Some(model) = &receipt.model {
        let place = if model.backend == BackendKind::RemoteApi {
            "remote"
        } else {
            "local"
        };
        row("Model", format!("{} ({place})", name(&model.id)));
    }
    row(
        "Agents",
        format!(
            "{} Scouts, {} Skeptics, {} quarantined",
            count(totals.scouts),
            count(totals.skeptics),
            count(totals.quarantined)
        ),
    );
    row(
        "Work",
        format!(
            "{} turns in {} epochs, {} tokens",
            count(totals.turns),
            count(totals.epochs),
            count(receipt.usage_total_tokens)
        ),
    );
    if !totals.refused.is_empty() {
        let all: u64 = totals.refused.iter().map(|(_, turns)| turns).sum();
        let by_cause: Vec<String> = totals
            .refused
            .iter()
            .map(|(cause, turns)| {
                let cause = cause.map_or("no valid action".to_owned(), |code| code_name(&code));
                format!("{cause} {}", count(*turns))
            })
            .collect();
        let hint = totals
            .refused
            .iter()
            .any(|(cause, _)| *cause == Some(SqlRejection::UnknownColumn))
            .then_some(
                ". An unknown column does not exist or is withheld from agents. `clear:` in the \
                 ontology file releases a withheld one",
            );
        row(
            "Refused turns",
            format!(
                "{} ({}){}",
                count(all),
                by_cause.join(", "),
                hint.unwrap_or_default()
            ),
        );
    }
    row("Cost", format!("{:.4} USD", receipt.spend.0 as f64 / 1e6));
    let steered = match totals.steered {
        0 => "no".to_owned(),
        times => format!("yes, {times} accepted commands changed the search"),
    };
    row("Steered by the operator", steered);
    row("Dataset", format!("`{}`", receipt.dataset_fingerprint));
    row("Split", format!("`{}`", receipt.split_hash));
    row("Vault", format!("`{}`", facts.frozen.vault_fingerprint));
    if let Some(freeze) = receipt.freeze_hash {
        row("Freeze", format!("`{freeze}`"));
    }
    row("Receipt", format!("`{}`", receipt.receipt_hash));
    if !facts.blind.is_empty() {
        row(
            "Limits that were off, because this machine does not report the value",
            facts.blind.join(", "),
        );
    }
    out.push_str("\n## Columns that agents could read\n\n");
    out.push_str(facts.columns);
}
