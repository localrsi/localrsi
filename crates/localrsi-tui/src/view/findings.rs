//! Findings with their falsifier results, and the certificates once the gate has closed.

use localrsi_types::{
    data::VaultIsolation,
    store::FalsifierMark,
    swarm::{HypothesisStatus, RunConfig, RunPhase},
    verify::{Correction, FalsifierKind, VaultCertificate, VaultVerdict, Verdict},
};
use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::Style,
    text::{Line, Span},
};

use super::{
    BAD, BOLD, Canvas, DIM, GOOD, Lines, PICKED, PLAIN, WARN, dim, field, heading, note, plain,
    span, window,
};
use crate::{
    app::App,
    fmt::{cell, count, level, p_exact, p_value, right, short, signed, words, wrap},
    model::{Finding, falsifier_label, falsifier_of},
};

pub fn draw(buffer: &mut Buffer, area: Rect, app: &mut App) {
    let width = usize::from(area.width);
    let height = usize::from(area.height);
    let mut canvas = Canvas::default();
    if width >= 150 {
        let right = width * 2 / 5;
        let left = width - right - 2;
        canvas.put(0, 0, left, table(app, left, height));
        let y = canvas.put(left + 2, 0, right, gate(app, right));
        canvas.put(left + 2, y, right, detail(app, right));
    } else if height >= 16 {
        let gate = gate(app, width);
        // The detail gets what it needs, up to half of the screen.
        let mut detail = detail(app, width);
        detail.truncate(height / 2);
        let rows = height.saturating_sub(gate.len() + detail.len());
        let y = canvas.put(0, 0, width, gate);
        canvas.put(0, y, width, table(app, width, rows));
        canvas.put(0, height - detail.len(), width, detail);
    } else {
        // The isolation level stays on every screen that shows a Vault result.
        let badge: Lines = app
            .store
            .certificates
            .first()
            .map(|c| Line::from(isolation_badge(c.isolation)))
            .into_iter()
            .collect();
        let rows = height.saturating_sub(badge.len());
        let y = canvas.put(0, 0, width, badge);
        canvas.put(0, y, width, table(app, width, rows));
    }
    canvas.draw(buffer, area, &mut 0);
}

const fn isolation_text(isolation: VaultIsolation) -> (&'static str, &'static str, Style) {
    match isolation {
        VaultIsolation::Physical => ("▣", "physical split", GOOD),
        VaultIsolation::DatabaseRole => ("▤", "database role + fenced PG", GOOD),
        VaultIsolation::Rewriter => ("▥", "fenced PG, rewriter only", WARN),
    }
}

fn isolation_badge(isolation: VaultIsolation) -> Span<'static> {
    let (mark, text, style) = isolation_text(isolation);
    span(format!("[{mark} {text}]"), style)
}

const fn correction_text(correction: Correction) -> &'static str {
    match correction {
        Correction::BenjaminiHochberg => "BH-FDR",
        Correction::BenjaminiYekutieli => "BY-FDR",
        Correction::Holm => "Holm",
    }
}

fn gate(app: &App, width: usize) -> Lines {
    let mut lines = vec![heading("Vault gate", width)];
    let Some(c) = app.store.certificates.first() else {
        let state = match app.snapshot.phase {
            RunPhase::Gate => "Open. Results appear when all certificates are committed.",
            phase if phase > RunPhase::Gate => "Closed. No certificates in the store.",
            _ => "Sealed. No Vault row has been read.",
        };
        lines.push(note(state));
        if let Some(RunConfig::Discover { config }) =
            app.store.record.as_ref().map(|r| &r.run.config)
        {
            lines.push(Line::from(vec![
                dim("Requires at least "),
                isolation_badge(config.min_isolation),
                dim(format!(
                    "  {} at α = {}",
                    correction_text(config.correction),
                    level(config.alpha.get())
                )),
            ]));
        }
        return lines;
    };
    let certified = app
        .store
        .certificates
        .iter()
        .filter(|c| c.verdict == VaultVerdict::Certified)
        .count();
    lines.push(Line::from(vec![
        isolation_badge(c.isolation),
        span(
            format!(
                "  {certified} of {} certified",
                app.store.certificates.len()
            ),
            BOLD,
        ),
        dim(format!("  freeze {}", short(&c.freeze_hash))),
    ]));
    lines.push(Line::from(vec![
        plain(format!(
            "{} look {}: α/2^{} = {}",
            correction_text(c.correction),
            c.look,
            c.look,
            level(c.alpha_look.get())
        )),
        dim(format!(
            "  denominator {}, M {} + {} earlier",
            count(c.denominator),
            count(c.m_run),
            count(c.m_prior)
        )),
    ]));
    lines
}

const fn status_style(status: HypothesisStatus) -> Style {
    match status {
        HypothesisStatus::Certified => GOOD,
        HypothesisStatus::Refuted | HypothesisStatus::VaultRejected => BAD,
        HypothesisStatus::Survived | HypothesisStatus::Finalist => PLAIN,
        _ => DIM,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mark {
    Passed,
    Rejected,
    Unresolved,
    NotApplicable,
    Unknown,
}

impl Mark {
    const fn show(self) -> (&'static str, &'static str, Style) {
        match self {
            Self::Passed => ("✓", "no objection", GOOD),
            Self::Rejected => ("✗", "rejected", BAD),
            Self::Unresolved => ("?", "unresolved", WARN),
            Self::NotApplicable => ("–", "not applicable", DIM),
            Self::Unknown => ("·", "no result", DIM),
        }
    }
}

/// The certificate wins, because its checks ran again on the Vault. Then what the store has from
/// Discovery. A status says nothing about a single falsifier: a claim survives one that did not
/// apply too (P2-M17).
fn mark(app: &App, finding: &Finding, kind: FalsifierKind) -> Mark {
    if let Some(result) = app
        .store
        .certificate(finding.id)
        .and_then(|c| c.vault_checks.iter().find(|r| r.falsifier == kind))
    {
        return match (&result.verdict, result.applicable) {
            (_, false) => Mark::NotApplicable,
            (Verdict::Pass, true) => Mark::Passed,
            (Verdict::Reject { .. }, true) => Mark::Rejected,
            (Verdict::Unresolved { .. }, true) => Mark::Unresolved,
        };
    }
    let refuted = app.refuted.get(&finding.id);
    if finding.status == HypothesisStatus::Refuted
        && refuted.is_some_and(|check| falsifier_of(*check) == kind)
    {
        return Mark::Rejected;
    }
    match finding.check(kind) {
        Some(FalsifierMark::Pass) => Mark::Passed,
        Some(FalsifierMark::Reject) => Mark::Rejected,
        Some(FalsifierMark::Unresolved) => Mark::Unresolved,
        Some(FalsifierMark::NotApplicable) => Mark::NotApplicable,
        None => Mark::Unknown,
    }
}

fn table(app: &App, width: usize, height: usize) -> Lines {
    let total = app.store.findings_total;
    let shown = app.order.len() as u64;
    let title = if shown < total {
        format!("Findings, best {shown} of {total}, by {}", app.sort.label())
    } else {
        format!("Findings, {total}, by {}", app.sort.label())
    };
    let mut lines = vec![heading(&title, width)];
    if app.order.is_empty() {
        lines.push(note("No candidate has passed its Discovery test yet."));
        return lines;
    }
    let vault = !app.store.certificates.is_empty();
    let wide = width >= 72;
    // On a narrow screen the Vault's p-value takes the place of the one from Discovery.
    let discovery = !vault || width >= 44;
    let status_width = if width >= 34 { 10 } else { 6 };
    let mut head = format!("  {:<8} {:<status_width$}", "finding", "status");
    if discovery {
        head.push_str(&format!(" {:>10}", "p disc."));
    }
    if vault {
        head.push_str(&format!(" {:>10}", "p vault"));
    }
    if wide {
        head.push_str(&format!(" {:>9} {:>3} {:<5}", "effect", "isl", "ESLBF"));
        head.push_str(" statement");
    }
    lines.push(note(head));
    let rows = height.saturating_sub(2).max(1);
    let start = window(app.finding, app.order.len(), rows);
    for (at, index) in app.order.iter().enumerate().skip(start).take(rows) {
        let Some(finding) = app.store.findings.get(*index) else {
            continue;
        };
        let picked = at == app.finding;
        let code = finding.code.clone().unwrap_or_else(|| short(&finding.id));
        let p = |p: Option<_>| right(&p.map_or_else(|| "–".to_owned(), p_value), 10);
        let mut spans = vec![
            span(
                format!("{} {} ", if picked { "▸" } else { " " }, cell(&code, 8)),
                if picked { PICKED } else { PLAIN },
            ),
            span(
                cell(status_word(finding.status), status_width),
                status_style(finding.status),
            ),
        ];
        if discovery {
            spans.push(plain(format!(" {}", p(finding.p))));
        }
        if vault {
            let result = app
                .store
                .certificate(finding.id)
                .and_then(|c| c.vault.as_ref())
                .map(|t| t.p);
            spans.push(plain(format!(" {}", p(result))));
        }
        if wide {
            let effect = finding.effect.map_or_else(|| "–".to_owned(), signed);
            spans.push(plain(format!(
                " {} {:>3} ",
                right(&effect, 9),
                finding.island
            )));
            for kind in FalsifierKind::ALL {
                let (symbol, _, style) = mark(app, finding, kind).show();
                spans.push(span(symbol, style));
            }
            spans.push(plain(format!(" {}", finding.statement)));
        }
        lines.push(Line::from(spans));
    }
    lines
}

const fn status_word(status: HypothesisStatus) -> &'static str {
    match status {
        HypothesisStatus::VaultRejected => "vault no",
        HypothesisStatus::Certified => "certified",
        HypothesisStatus::Finalist => "finalist",
        HypothesisStatus::Survived => "survived",
        HypothesisStatus::Candidate => "candidate",
        HypothesisStatus::Refuted => "refuted",
        HypothesisStatus::Unsupported => "unsupp.",
        HypothesisStatus::Registered => "registered",
        HypothesisStatus::Abandoned => "abandoned",
        HypothesisStatus::Implicit => "implicit",
    }
}

fn detail(app: &App, width: usize) -> Lines {
    let Some(finding) = app.selected_finding() else {
        return Lines::new();
    };
    let certificate = app.store.certificate(finding.id);
    let code = finding.code.clone().unwrap_or_else(|| short(&finding.id));
    let mut lines = vec![heading(&format!("Finding {code}"), width)];
    if let Some(c) = certificate {
        lines.extend(certificate_lines(c));
    } else {
        lines.push(field(
            "Discovery",
            format!(
                "p = {}, {}, n = {}",
                finding.p.map_or_else(|| "–".to_owned(), p_exact),
                finding.method,
                count(finding.n)
            ),
        ));
    }
    lines.extend(falsifiers(app, finding, width));
    if let Some(check) = app.refuted.get(&finding.id) {
        lines.push(field("Refuted by", words(check)));
    }
    lines.extend(
        wrap(&finding.statement, width, 3)
            .into_iter()
            .map(Line::from),
    );
    lines
}

/// One badge per falsifier, on as many lines as they need: what did not run must not be cut off.
fn falsifiers(app: &App, finding: &Finding, width: usize) -> Lines {
    let mut lines = vec![Line::default()];
    for kind in FalsifierKind::ALL {
        let mark = mark(app, finding, kind);
        let (symbol, meaning, style) = mark.show();
        let mut badge = vec![span(format!("{symbol} {}", falsifier_label(kind)), style)];
        if mark != Mark::Passed {
            badge.push(dim(format!(" {meaning}")));
        }
        let columns: usize = badge.iter().map(Span::width).sum();
        match lines.last_mut() {
            Some(line) if line.spans.is_empty() => line.spans = badge,
            Some(line) if line.width() + 2 + columns <= width => {
                line.push_span("  ");
                line.spans.extend(badge);
            }
            _ => lines.push(Line::from(badge)),
        }
    }
    lines
}

fn certificate_lines(c: &VaultCertificate) -> Lines {
    let (word, style) = match c.verdict {
        VaultVerdict::Certified => ("✓ CERTIFIED".to_owned(), GOOD),
        other => (format!("✗ {}", words(&other)), BAD),
    };
    let vault = match &c.vault {
        Some(test) => {
            let effect = test.effect.map_or_else(String::new, |e| {
                format!(
                    ", {} {} [{}, {}]",
                    words(&e.kind),
                    signed(e.value.get()),
                    signed(e.ci95_low.get()),
                    signed(e.ci95_high.get())
                )
            });
            format!("p = {}, n = {}{effect}", p_exact(test.p), count(test.n))
        }
        None => "the test could not run on the Vault".to_owned(),
    };
    vec![
        Line::from(vec![
            span(format!("{word}  "), style.patch(BOLD)),
            isolation_badge(c.isolation),
        ]),
        field("Vault", vault),
        field(
            "Adjusted",
            format!(
                "p = {} against α/2^{} = {}, rank {}, denominator {}",
                p_exact(c.p_adjusted),
                c.look,
                level(c.alpha_look.get()),
                c.rank,
                count(c.denominator)
            ),
        ),
        field(
            "Discovery",
            format!(
                "p = {}, n = {}",
                p_exact(c.discovery.p),
                count(c.discovery.n)
            ),
        ),
        field(
            "Hashes",
            format!(
                "claim {} split {} query {}",
                short(&c.claim_hash),
                short(&c.split_hash),
                short(&c.query_receipt)
            ),
        ),
    ]
}
