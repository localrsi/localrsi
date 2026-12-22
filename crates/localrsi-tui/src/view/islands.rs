//! Island bandit and the MAP-Elites archive.

use ratatui::{
    buffer::Buffer,
    layout::Rect,
    text::{Line, Span},
};

use super::{
    BOLD, Canvas, DIM, GOOD, Lines, MARK, PICKED, PLAIN, WARN, dim, heading, meter, note, plain,
    span,
};
use crate::{
    app::App,
    fmt::{cell, percent, short},
    model::GridAxis,
};

const TABLE_WIDTH: usize = 80;

pub fn draw(buffer: &mut Buffer, area: Rect, app: &mut App) {
    let width = usize::from(area.width);
    let mut canvas = Canvas::default();
    if width >= TABLE_WIDTH + 60 {
        canvas.put(0, 0, TABLE_WIDTH, table(app, TABLE_WIDTH));
        let x = TABLE_WIDTH + 2;
        canvas.put(x, 0, width - x, grid(app, width - x));
    } else {
        let y = canvas.put(0, 0, width, table(app, width));
        canvas.put(0, y, width, grid(app, width));
    }
    let scroll = &mut app.scroll[1];
    if std::mem::take(&mut app.reveal) {
        // Two lines stand above the first island.
        let row = app.island + 2;
        let height = usize::from(area.height).saturating_sub(1);
        *scroll = (*scroll)
            .min(row.saturating_sub(2))
            .max((row + 1).saturating_sub(height));
    }
    canvas.draw(buffer, area, scroll);
}

fn table(app: &App, width: usize) -> Lines {
    let mut lines = vec![heading("Islands", width)];
    let wide = width >= 60;
    let bar = if wide {
        width.saturating_sub(58).clamp(4, 14)
    } else {
        0
    };
    lines.push(note(if wide {
        format!(
            "  {:>3} {:bar$} {:>6} {:>6} {:>6} {:>6} {:>5} {:>6}  {}",
            "isl", "share", "", "yield", "active", "live", "cells", "pruned", "state"
        )
    } else {
        "  isl  share  yield active cells".to_owned()
    }));
    if app.snapshot.islands.is_empty() {
        lines.push(note("No islands yet. They are formed in Scout."));
        return lines;
    }
    for (at, island) in app.snapshot.islands.iter().enumerate() {
        let picked = at == app.island;
        let style = if picked { PICKED } else { PLAIN };
        let mark = if picked { "▸" } else { " " };
        let share = percent(island.share_milli);
        let reward = percent(island.mean_reward_milli);
        let mut spans = vec![span(format!("{mark} {:>3} ", island.island), style)];
        if wide {
            let pruned = app.totals.pruned.get(at).copied().unwrap_or(0);
            spans.extend(meter(island.share_milli.into(), 1_000, bar, MARK));
            spans.push(plain(format!(
                " {share:>6} {reward:>6} {:>6} {:>6} {:>5} {pruned:>6}  ",
                island.active, island.live, island.cells
            )));
        } else {
            spans.push(plain(format!(
                "{share:>6} {reward:>6} {:>6} {:>5} ",
                island.active, island.cells
            )));
        }
        if island.muted {
            spans.push(span("muted ", WARN));
        }
        if app.pulses(island.island) {
            spans.push(span("⇄ migrating", GOOD));
        }
        lines.push(Line::from(spans));
    }
    if !app.live {
        lines.push(note(
            "Shares, yield and pruning are known only to the owner of the run.",
        ));
    }
    if let Some(m) = app.migration {
        lines.push(note(format!(
            "Last migration: {} elites, island {} → {}",
            m.elites, m.from, m.to
        )));
    }
    lines
}

/// Density carries the score, so the map also works without color.
fn shade(score: f64) -> &'static str {
    match score {
        s if s < 0.25 => "░░",
        s if s < 0.5 => "▒▒",
        s if s < 0.75 => "▓▓",
        _ => "██",
    }
}

fn grid(app: &App, width: usize) -> Lines {
    let scope = match app.selected_island() {
        Some(island) if !app.all_islands => format!("island {island}"),
        _ => "all islands".to_owned(),
    };
    let mut lines = vec![heading(&format!("MAP-Elites archive, {scope}"), width)];
    if app.grid.rows.is_empty() {
        lines.push(note("No occupied cells yet."));
        return lines;
    }
    let (row_name, cells) = match app.axis {
        GridAxis::Niche => ("entity/measure", app.grid.rows.len() * 10),
        GridAxis::Complexity => ("query complexity", 40),
    };
    // Ten bands, and the best score with its elite where they fit.
    let step = if width >= 48 { 3 } else { 2 };
    let tail = match width {
        0..34 => 0,
        34..60 => 6,
        _ => 15,
    };
    let label = width.saturating_sub(10 * step + tail + 1).clamp(4, 36);
    let bands: String = (0..10).map(|b| format!("{b:<step$}")).collect();
    let mut head = vec![dim(cell(row_name, label)), plain(" "), dim(bands)];
    if tail > 0 {
        head.push(dim(" best"));
    }
    if tail > 6 {
        head.push(dim("  elite"));
    }
    lines.push(Line::from(head));
    for row in &app.grid.rows {
        let mut spans: Vec<Span<'static>> = vec![plain(cell(&row.label, label)), plain(" ")];
        for best in row.best {
            let gap = " ".repeat(step - 2);
            spans.push(match best {
                Some(score) => span(format!("{}{gap}", shade(score)), MARK),
                None => span(format!("· {gap}"), DIM),
            });
        }
        if tail > 0 {
            spans.push(span(format!(" {:<5.3}", row.top.0), BOLD));
        }
        if tail > 6 {
            spans.push(dim(format!(" {}", short(&row.top.1))));
        }
        lines.push(Line::from(spans));
    }
    lines.push(note(format!(
        "{} of {cells} shown cells occupied, {} elites",
        app.grid.occupied,
        app.store.elites.len()
    )));
    lines.push(Line::from(vec![
        dim("columns: effect band   score "),
        span("░░", MARK),
        dim(" <.25 "),
        span("▒▒", MARK),
        dim(" <.5 "),
        span("▓▓", MARK),
        dim(" <.75 "),
        span("██", MARK),
    ]));
    lines
}
