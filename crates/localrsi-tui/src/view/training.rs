//! Hardware, trainer and cluster.

use std::collections::BTreeMap;

use localrsi_types::{
    cluster::{ClusterNode, NodeRole, NodeState},
    hardware::{Accelerator, HardwareProfile, RdmaStatus},
    num::FiniteF64,
    specialize::TrainMetrics,
};
use ratatui::{buffer::Buffer, layout::Rect, text::Line};

use super::{
    BAD, Canvas, GOOD, Lines, MARK, PLAIN, WARN, dim, field, heading, meter, note, plain, span,
};
use crate::{
    app::App,
    fmt::{bytes, cell, clean, count, signed, spark, words},
    model::{active_tier, tier_label},
};

/// Rollouts further behind the trainer are dropped (FR-081).
const MAX_LAG: u64 = 2;
/// TR-42.
const MAX_DRIFT: f64 = 0.05;

pub fn draw(buffer: &mut Buffer, area: Rect, app: &mut App) {
    let width = usize::from(area.width);
    let mut canvas = Canvas::default();
    let mut y;
    if width >= 100 {
        let each = width / 2 - 1;
        y = canvas.put(0, 0, each, hardware(app, each));
        let x = each + 2;
        let other = canvas.put(x, 0, width - x, trainer(app, width - x));
        let other = canvas.put(x, other, width - x, adapters(app, width - x));
        y = y.max(other);
    } else {
        y = canvas.put(0, 0, width, trainer(app, width));
        y = canvas.put(0, y, width, adapters(app, width));
        y = canvas.put(0, y, width, hardware(app, width));
    }
    canvas.put(0, y, width, nodes(app, width));
    canvas.draw(buffer, area, &mut app.scroll[3]);
}

fn chip(profile: &HardwareProfile) -> String {
    match &profile.accelerator {
        Accelerator::AppleGpu { chip, gpu_cores } => {
            clean(&format!("{chip}, {gpu_cores} GPU cores"))
        }
        Accelerator::Nvidia { name, count, .. } => clean(&format!("{count} × {name}")),
        Accelerator::None => "CPU only".to_owned(),
    }
}

fn rdma(status: &RdmaStatus) -> String {
    if status.blockers.is_empty() && status.enabled == Some(true) {
        format!("TB{} RDMA ready", status.thunderbolt_generation)
    } else if status.thunderbolt_generation == 0 {
        "no Thunderbolt".to_owned()
    } else {
        format!("TB{} LAN only", status.thunderbolt_generation)
    }
}

fn hardware(app: &App, width: usize) -> Lines {
    let mut lines = vec![heading("Hardware and tiers", width)];
    let active = app
        .store
        .record
        .as_ref()
        .and_then(|r| active_tier(&r.run.config));
    lines.push(field(
        "Active tier",
        active.map_or("none, this run does not train", tier_label),
    ));
    if let Some(profile) = &app.machine.hardware {
        lines.push(field("Machine", chip(profile)));
        let ceiling = profile.gpu_ceiling.map_or_else(String::new, |c| {
            let how = if c.measured { "measured" } else { "estimated" };
            format!(", GPU ceiling {} {how}", bytes(c.bytes))
        });
        lines.push(field(
            "Memory",
            format!("{} RAM{ceiling}", bytes(profile.ram_bytes)),
        ));
        lines.push(field("JACCL", rdma(&profile.rdma)));
        for blocker in &profile.rdma.blockers {
            lines.push(note(format!("            {}", clean(blocker))));
        }
    } else {
        lines.push(note("No hardware profile was passed to this view."));
    }
    let Some(plan) = &app.machine.plan else {
        return lines;
    };
    for tier in &plan.assignments {
        let on = active == Some(tier.tier);
        lines.push(Line::from(vec![
            span(if on { "▸ " } else { "✓ " }, GOOD),
            plain(cell(tier_label(tier.tier), 17)),
            dim(format!(
                "{} {}{}",
                bytes(tier.estimated_peak_bytes),
                clean(&tier.model),
                if tier.tight { ", tight" } else { "" }
            )),
        ]));
    }
    for tier in &plan.blocked {
        lines.push(Line::from(vec![
            dim("– "),
            dim(cell(tier_label(tier.tier), 17)),
            dim(clean(&tier.constraint)),
        ]));
    }
    lines
}

/// One series with its own scale and its newest value.
fn curve(
    app: &App,
    label: &str,
    width: usize,
    pick: impl Fn(&TrainMetrics) -> Option<FiniteF64>,
) -> Line<'static> {
    let values: Vec<f64> = app
        .training
        .iter()
        .filter_map(|(_, m)| pick(m))
        .map(FiniteF64::get)
        .collect();
    let Some(last) = values.last() else {
        return field(label, "–");
    };
    let room = width.saturating_sub(12 + 11).clamp(4, 60);
    Line::from(vec![
        dim(format!("{label:<11} ")),
        span(spark(&values, room), MARK),
        plain(format!(" {}", signed(*last))),
    ])
}

fn trainer(app: &App, width: usize) -> Lines {
    let mut lines = vec![heading("Trainer", width)];
    let Some(checkpoint) = &app.store.checkpoint else {
        lines.push(note("No training checkpoint in this run."));
        return lines;
    };
    let m = &checkpoint.metrics;
    lines.push(field(
        "Step",
        format!(
            "{}, {} checkpoints seen",
            count(checkpoint.step),
            app.training.len()
        ),
    ));
    lines.push(curve(app, "Reward", width, |m| m.reward_mean));
    lines.push(curve(app, "Loss", width, |m| m.loss));
    lines.push(curve(app, "KL/token", width, |m| m.kl));
    let number = |v: Option<f64>| v.map_or_else(|| "–".to_owned(), |v| format!("{v:.3}"));
    lines.push(field(
        "Health",
        format!(
            "invalid {}, abstain {}, equal-reward groups {}",
            number(m.invalid_action_rate.map(|v| v.get())),
            number(m.abstention_rate.map(|v| v.get())),
            number(m.zero_variance_groups.map(|v| v.get()))
        ),
    ));
    lines.push(field(
        "Speed",
        format!(
            "{} tok/s, {} active",
            m.tokens_per_second
                .map_or_else(|| "–".to_owned(), |v| format!("{:.0}", v.get())),
            m.active_memory_bytes.map_or_else(|| "–".to_owned(), bytes)
        ),
    ));
    lines
}

/// The newest version anyone has.
fn head_version(app: &App) -> u64 {
    let nodes = app.store.nodes.iter().map(|n| n.adapter_version).max();
    let trainer = app.store.checkpoint.as_ref().map(|c| c.adapter.version);
    nodes.max(trainer).unwrap_or(0)
}

fn adapters(app: &App, width: usize) -> Lines {
    let mut lines = vec![heading("LoRA adapter", width)];
    let head = head_version(app);
    lines.push(match &app.store.checkpoint {
        Some(c) => field(
            "Version",
            format!(
                "v{}, rank {}, {} on {}",
                c.adapter.version,
                c.adapter.rank,
                bytes(c.adapter.size_bytes),
                clean(&c.adapter.base_model)
            ),
        ),
        None if head > 0 => field("Version", format!("v{head} on the nodes")),
        None => field("Version", "base model, no adapter"),
    });
    let workers: Vec<_> = app
        .store
        .nodes
        .iter()
        .filter(|n| n.role == NodeRole::RolloutWorker)
        .collect();
    if workers.is_empty() {
        return lines;
    }
    let mut lags: BTreeMap<u64, u64> = (0..=MAX_LAG).map(|lag| (lag, 0)).collect();
    for node in &workers {
        let lag = head.saturating_sub(node.adapter_version).min(MAX_LAG + 1);
        *lags.entry(lag).or_default() += 1;
    }
    for (lag, nodes) in lags {
        let late = lag > MAX_LAG;
        let label = if late {
            format!("lag > {MAX_LAG}")
        } else {
            format!("lag {lag}")
        };
        let bar = width.saturating_sub(12 + 24).clamp(4, 30);
        let style = if late { WARN } else { MARK };
        let [fill, track] = meter(nodes, workers.len() as u64, bar, style);
        lines.push(Line::from(vec![
            dim(format!("{label:<11} ")),
            fill,
            track,
            plain(format!(
                " {nodes} of {} workers{}",
                workers.len(),
                if late { ", dropped" } else { "" }
            )),
        ]));
    }
    lines
}

fn nodes(app: &App, width: usize) -> Lines {
    let mut lines = vec![heading("Nodes", width)];
    if app.store.nodes.is_empty() {
        lines.push(note("No paired nodes known to this view."));
        return lines;
    }
    lines.push(note(format!(
        "  {:<14} {:<9} {:<9} {:>5} {:>7} {:>4} {:>7} {:>10}  {}",
        "name", "role", "state", "slots", "adapter", "lag", "drift", "link", "fabric"
    )));
    let head = head_version(app);
    lines.extend(app.store.nodes.iter().map(|node| node_line(node, head)));
    lines
}

fn node_line(node: &ClusterNode, head: u64) -> Line<'static> {
    let (mark, style) = match node.state {
        NodeState::Ready => ("●", GOOD),
        NodeState::Syncing => ("◐", WARN),
        NodeState::Draining => ("◌", WARN),
        NodeState::Lost => ("✗", BAD),
    };
    let role = match node.role {
        NodeRole::Coordinator => "trainer",
        NodeRole::RolloutWorker => "rollout",
    };
    let lag = head.saturating_sub(node.adapter_version);
    let drift = node.logprob_drift.map(FiniteF64::get);
    let high = drift.is_some_and(|d| d > MAX_DRIFT);
    Line::from(vec![
        span(format!("{mark} "), style),
        plain(format!("{} {role:<9} ", cell(&node.name, 14))),
        span(format!("{:<9}", words(&node.state)), style),
        plain(format!(
            " {:>5} {:>7} ",
            node.slots,
            format!("v{}", node.adapter_version)
        )),
        span(
            format!("{lag:>4}"),
            if lag > MAX_LAG { WARN } else { PLAIN },
        ),
        span(
            format!(
                " {:>6}{}",
                drift.map_or_else(|| "–".to_owned(), |d| format!("{d:.3}")),
                if high { "!" } else { " " }
            ),
            if high { WARN } else { PLAIN },
        ),
        plain(format!(" {:>8}/s  ", bytes(node.link_bytes_per_second))),
        dim(format!(
            "{}, {}",
            rdma(&node.hardware.rdma),
            chip(&node.hardware)
        )),
    ])
}
