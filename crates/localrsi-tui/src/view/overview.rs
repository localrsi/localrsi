//! Control plane at a glance.

use localrsi_types::{
    control::{AgentActivity as A, BreakerState, MemoryLevel},
    swarm::HypothesisStatus,
    verify::VaultVerdict,
};
use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::Style,
    text::{Line, Span},
};

use super::{
    BAD, Canvas, DIM, GOOD, Lines, MARK, PLAIN, WARN, clipped, dim, field, heading, meter, note,
    plain, span,
};
use crate::{
    app::App,
    fmt::{bytes, cell, count, p_value, percent, right, signed, words},
    model::{by_p, falsifier_label, falsifier_of},
};

/// Pool limits of `08`, section 7.2.
const SQL_LEADERS: u32 = 4;
const SANDBOX_WORKERS: u32 = 2;
/// Entry thresholds of `08`, section 7.3, and the limit of NFR-001.
const SOFT: u64 = 35_000_000;
const HARD: u64 = 45_000_000;
const EMERGENCY: u64 = 48_000_000;
const LIMIT: u64 = 50_000_000;

const GAP: usize = 2;

type Panel = fn(&App, usize) -> Lines;

pub fn draw(buffer: &mut Buffer, area: Rect, app: &mut App) {
    let width = usize::from(area.width);
    let columns = match width {
        0..72 => 1,
        72..150 => 2,
        _ => 3,
    };
    let each = (width + GAP) / columns - GAP;
    let groups: [&[Panel]; 3] = match columns {
        1 => [&[funnel, lanes, memory, ledger, caches, agents], &[], &[]],
        2 => [&[lanes, caches, agents], &[funnel, ledger, memory], &[]],
        _ => [&[lanes, caches], &[funnel, ledger], &[memory, agents]],
    };
    let mut canvas = Canvas::default();
    let mut bottom = 0;
    for (at, panels) in groups.iter().enumerate() {
        let mut y = 0;
        for panel in *panels {
            y = canvas.put(at * (each + GAP), y, each, panel(app, each));
        }
        bottom = bottom.max(y);
    }
    let left = usize::from(area.height).saturating_sub(bottom).clamp(6, 24);
    bottom = canvas.put(0, bottom, width, board(app, width, left));
    if width >= 72 {
        canvas.put(0, bottom, width, swarm_map(app, width));
    }
    canvas.draw(buffer, area, &mut app.scroll[0]);
}

/// `label  ██████····  value`
fn gauge(label: &str, value: u32, full: u32, width: usize, text: String) -> Line<'static> {
    let bar = width.saturating_sub(9 + 20).clamp(4, 40);
    let [fill, track] = meter(value.into(), full.into(), bar, MARK);
    Line::from(vec![
        dim(format!("{label:<8} ")),
        fill,
        track,
        plain(format!(" {text}")),
    ])
}

fn lanes(app: &App, width: usize) -> Lines {
    let mut lines = vec![heading("Lanes and pools", width)];
    if !app.live {
        lines.push(note("Known only to the process that owns the run."));
        return lines;
    }
    let totals = &app.totals;
    let pools = &app.snapshot.pools;
    lines.push(gauge(
        "LLM",
        totals.lanes_busy,
        totals.lanes,
        width,
        format!("{}/{} lanes", totals.lanes_busy, totals.lanes),
    ));
    lines.push(gauge(
        "SQL",
        pools.sql_running,
        SQL_LEADERS,
        width,
        format!(
            "{}/{SQL_LEADERS}, {} waiting",
            pools.sql_running, pools.sql_waiting
        ),
    ));
    lines.push(gauge(
        "Sandbox",
        pools.sandbox_running,
        SANDBOX_WORKERS,
        width,
        format!("{}/{SANDBOX_WORKERS} workers", pools.sandbox_running),
    ));
    lines.push(Line::from(vec![
        dim("Verifier "),
        plain(format!("{} running", pools.verifier_running)),
        dim(" · "),
        plain(format!("{} tok/s", count(totals.tokens_per_second.into()))),
    ]));
    for route in &app.snapshot.routes {
        let (mark, style) = match route.breaker {
            BreakerState::Closed => ("●", GOOD),
            BreakerState::HalfOpen => ("◐", WARN),
            BreakerState::Open => ("○", BAD),
        };
        let tail = format!(
            " {:>3}/{:<3} {:>5} t/s {}",
            route.lanes_busy,
            route.lanes,
            count(route.tokens_per_second.into()),
            words(&route.breaker),
        );
        let model = crate::fmt::clean(&route.model);
        lines.push(Line::from(vec![
            span(format!("{mark} "), style),
            plain(cell(&model, width.saturating_sub(tail.len() + 2).max(6))),
            dim(tail),
        ]));
    }
    lines
}

fn caches(app: &App, width: usize) -> Lines {
    let mut lines = vec![heading("Caches", width)];
    if !app.live {
        lines.push(note("Known only to the process that owns the run."));
        return lines;
    }
    lines.push(match app.totals.cache_hit_milli {
        Some(milli) => gauge(
            "Prefix",
            milli,
            1_000,
            width,
            format!("{} of prompt", percent(milli)),
        ),
        None => field("Prefix", "no route yet"),
    });
    let joined = app.snapshot.pools.sql_coalesced;
    // A joined query is a step like any other, so all SQL steps are the base. Only a complete
    // history gives a rate.
    lines.push(if app.history_complete() && app.sql_steps > 0 {
        let milli = (joined.saturating_mul(1_000) / app.sql_steps).min(1_000) as u32;
        gauge(
            "SQL join",
            milli,
            1_000,
            width,
            format!("{} of {}", percent(milli), count(app.sql_steps)),
        )
    } else {
        field("SQL join", format!("{} queries", count(joined)))
    });
    lines.push(Line::from(vec![
        dim("SQL memo "),
        dim("not part of the snapshot"),
    ]));
    lines
}

fn memory(app: &App, width: usize) -> Lines {
    let mut lines = vec![heading("Control-plane memory", width)];
    if !app.live {
        lines.push(note("Known only to the process that owns the run."));
        return lines;
    }
    let (mark, style) = match app.snapshot.memory {
        MemoryLevel::Normal => ("✓", GOOD),
        MemoryLevel::Soft => ("▲", WARN),
        MemoryLevel::Hard => ("▲▲", BAD),
        MemoryLevel::Emergency => ("‼", BAD),
    };
    let governed = app.snapshot.governed_bytes;
    lines.push(Line::from(vec![
        span(format!("{mark} {}", words(&app.snapshot.memory)), style),
        plain(format!("  {} of {}", bytes(governed), bytes(LIMIT))),
    ]));
    let bar = width.clamp(10, 60);
    lines.push(Line::from(meter(governed, LIMIT, bar, style).to_vec()));
    let mut scale: Vec<char> = vec![' '; bar];
    for (at, letter) in [(SOFT, 'S'), (HARD, 'H'), (EMERGENCY, 'E')] {
        let x = (at as f64 / LIMIT as f64 * bar as f64) as usize;
        if let Some(slot) = scale.get_mut(x.min(bar - 1)) {
            *slot = letter;
        }
    }
    lines.push(note(scale.into_iter().collect::<String>()));
    lines.push(note("Soft 35 · Hard 45 · Emergency 48 MB"));
    lines
}

fn funnel(app: &App, width: usize) -> Lines {
    let mut lines = vec![heading("Pruning funnel", width)];
    let totals = &app.totals;
    let full = totals.scouts.max(1);
    let bar = width.saturating_sub(12 + 9).clamp(4, 40);
    let mut row = |label: &str, value: Option<u64>| {
        let [fill, track] = meter(value.unwrap_or(0), full.into(), bar, MARK);
        let text = value.map_or_else(|| "–".to_owned(), count);
        lines.push(Line::from(vec![
            dim(format!("{label:<11} ")),
            fill,
            track,
            plain(right(&text, 8)),
        ]));
    };
    row("Scouts", Some(totals.scouts.into()));
    for (rung, reached) in totals.reached.iter().enumerate() {
        // The store does not keep the rung.
        let known = app.live.then_some(u64::from(*reached));
        row(&format!("Rung {rung}"), known);
    }
    row("Finalists", app.finalists);
    let certified = app
        .store
        .certificates
        .iter()
        .filter(|c| c.verdict == VaultVerdict::Certified)
        .count();
    row(
        "Certified",
        (!app.store.certificates.is_empty()).then_some(certified as u64),
    );
    lines
}

fn ledger(app: &App, width: usize) -> Lines {
    let s = &app.snapshot;
    let mut lines = vec![heading("Hypothesis ledger", width)];
    lines.push(Line::from(vec![
        dim(format!("{:<11} ", "M, this run")),
        span(
            count(s.m_run),
            PLAIN.add_modifier(ratatui::style::Modifier::BOLD),
        ),
        dim(" tested or seen"),
    ]));
    lines.push(match app.store.certificates.first() {
        Some(c) => field(
            "M, vault",
            format!(
                "{} over {} looks",
                count(c.m_run.saturating_add(c.m_prior)),
                c.look
            ),
        ),
        None => field("M, vault", "charged when the gate opens"),
    });
    lines.push(field(
        "Candidates",
        format!("{} open", count(s.candidates.into())),
    ));
    lines.push(field(
        "Skeptics",
        format!(
            "{} survived, {} refuted",
            count(s.survived.into()),
            count(s.refuted.into())
        ),
    ));
    let spend = format!(
        "{} tokens, ${}.{:02}",
        count(s.tokens),
        s.spend.0 / 1_000_000,
        s.spend.0 / 10_000 % 100
    );
    lines.push(field("Spent", spend));
    if app.live {
        lines.push(field(
            "Diversity",
            format!(
                "{}, {} near duplicates",
                percent(s.diversity_milli),
                count(s.near_rejections)
            ),
        ));
    }
    lines
}

const fn activity_mark(activity: A) -> (&'static str, Style) {
    match activity {
        A::Parked => ("·", DIM),
        A::Ready => ("○", PLAIN),
        A::Leased => ("◌", PLAIN),
        A::Generating => ("●", MARK),
        A::AwaitSql => ("s", PLAIN),
        A::AwaitTransform => ("t", PLAIN),
        A::AwaitVerify => ("v", PLAIN),
        A::Backoff => ("~", WARN),
        A::AtRung => ("=", PLAIN),
        A::Held => ("h", WARN),
        A::Finished => ("✓", GOOD),
        A::Pruned => ("x", DIM),
        A::BudgetExhausted => ("$", WARN),
        A::Quarantined => ("q", BAD),
        A::Failed => ("!", BAD),
        A::Cancelled => ("-", DIM),
    }
}

const ACTIVITIES: [A; 16] = [
    A::Generating,
    A::Ready,
    A::Leased,
    A::AwaitSql,
    A::AwaitTransform,
    A::AwaitVerify,
    A::AtRung,
    A::Backoff,
    A::Held,
    A::Parked,
    A::Finished,
    A::Pruned,
    A::BudgetExhausted,
    A::Quarantined,
    A::Failed,
    A::Cancelled,
];

/// Counts by state. It is also the legend of [`swarm_map`].
fn agents(app: &App, width: usize) -> Lines {
    let title = format!(
        "Agents: {} scouts, {} skeptics",
        app.totals.scouts, app.totals.skeptics
    );
    let mut lines = vec![heading(&title, width)];
    let cells: Vec<[Span<'static>; 3]> = ACTIVITIES
        .iter()
        .filter(|a| app.totals.activity(**a) > 0)
        .map(|a| {
            let (mark, style) = activity_mark(*a);
            [
                span(format!("{mark} "), style),
                plain(right(&app.totals.activity(*a).to_string(), 4)),
                dim(cell(&format!(" {}", words(a)), 14)),
            ]
        })
        .collect();
    for row in cells.chunks((width / 20).max(1)) {
        lines.push(Line::from(row.concat()));
    }
    lines
}

/// One character per agent, in slot order.
fn swarm_map(app: &App, width: usize) -> Lines {
    let agents = &app.snapshot.agents;
    if agents.is_empty() {
        return Lines::new();
    }
    let mut lines = vec![heading("Swarm map, one mark per agent", width)];
    for row in agents.chunks(width) {
        let mut spans: Vec<Span<'static>> = Vec::new();
        let mut run = String::new();
        let mut style = PLAIN;
        for agent in row {
            let (mark, next) = activity_mark(agent.activity);
            if next != style && !run.is_empty() {
                spans.push(span(std::mem::take(&mut run), style));
            }
            style = next;
            run.push_str(mark);
        }
        spans.push(span(run, style));
        lines.push(Line::from(spans));
    }
    lines
}

/// Strongest surviving findings and the latest refutations. The control plane keeps its own
/// cards to itself; these are made from the same receipts.
fn board(app: &App, width: usize, height: usize) -> Lines {
    let mut lines = vec![heading("Discovery board", width)];
    let findings = &app.store.findings;
    let mut best: Vec<_> = findings
        .iter()
        .filter(|f| {
            matches!(
                f.status,
                HypothesisStatus::Survived
                    | HypothesisStatus::Finalist
                    | HypothesisStatus::Certified
            )
        })
        .collect();
    best.sort_by(|a, b| by_p(a, b));
    let refuted: Vec<_> = findings
        .iter()
        .filter(|f| f.status == HypothesisStatus::Refuted)
        .filter_map(|f| app.refuted.get(&f.id).map(|check| (f, *check)))
        .take(3)
        .collect();
    if best.is_empty() && refuted.is_empty() {
        lines.push(note("No finding has survived its Skeptics yet."));
        return lines;
    }
    let room = height.saturating_sub(1 + refuted.len()).max(2);
    for finding in best.into_iter().take(room) {
        let p = finding.p.map_or_else(|| "–".to_owned(), p_value);
        let effect = finding.effect.map_or_else(|| "–".to_owned(), signed);
        let head = format!("i{:<2} p {p:<10} {effect:<9} ", finding.island);
        lines.push(Line::from(vec![
            span("✓ ", GOOD),
            plain(head.clone()),
            clipped(
                &finding.statement,
                width.saturating_sub(head.len() + 2),
                PLAIN,
            ),
        ]));
    }
    for (finding, check) in refuted {
        let head = format!(
            "{}: {}  ",
            falsifier_label(falsifier_of(check)),
            words(&check)
        );
        lines.push(Line::from(vec![
            span("✗ ", BAD),
            plain(head.clone()),
            clipped(
                &finding.statement,
                width.saturating_sub(head.len() + 2),
                DIM,
            ),
        ]));
    }
    lines
}
