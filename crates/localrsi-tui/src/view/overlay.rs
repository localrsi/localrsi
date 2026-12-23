//! Help and the confirmation of an early freeze.

use ratatui::{
    buffer::Buffer,
    layout::Rect,
    text::Line,
    widgets::{Block, Clear, Widget},
};

use super::{BOLD, Canvas, Lines, WARN, dim, note, plain, span};
use crate::app::{App, Overlay};

pub fn draw(buffer: &mut Buffer, area: Rect, app: &App) {
    let (title, lines) = match app.overlay {
        Overlay::None | Overlay::Filter => return,
        Overlay::Help => (" Keys ", help()),
        Overlay::ConfirmFreeze => (" Freeze early? ", confirm(app)),
    };
    let widest = lines.iter().map(Line::width).max().unwrap_or(0) + 4;
    let width = u16::try_from(widest).unwrap_or(u16::MAX).min(area.width);
    let height = u16::try_from(lines.len() + 2)
        .unwrap_or(u16::MAX)
        .min(area.height);
    let frame = Rect::new(
        area.x + (area.width - width) / 2,
        area.y + (area.height - height) / 2,
        width,
        height,
    );
    Clear.render(frame, buffer);
    let block = Block::bordered().title(title);
    let inner = block.inner(frame);
    block.render(frame, buffer);
    let mut canvas = Canvas::default();
    canvas.put(1, 0, usize::from(inner.width).saturating_sub(2), lines);
    canvas.draw(buffer, inner, &mut 0);
}

fn confirm(app: &App) -> Lines {
    vec![
        Line::from(vec![
            span("y", BOLD),
            plain(" freeze   any other key: cancel"),
        ]),
        Line::default(),
        plain("Scouting ends now and cannot be resumed.").into(),
        plain(format!(
            "{} open candidates still get their Skeptics.",
            app.snapshot.candidates
        ))
        .into(),
        plain("Then the finalists are fixed and the Vault").into(),
        plain("opens. This uses one look at the Vault.").into(),
        span("No steering is possible after the freeze.", WARN).into(),
    ]
}

fn help() -> Lines {
    let key =
        |keys: &str, what: &str| Line::from(vec![span(format!("{keys:<14} "), BOLD), plain(what)]);
    vec![
        key("1-5, Tab", "switch view"),
        key("j k, PgUp PgDn", "select or scroll; g G first, last"),
        key("[ ]", "select island, from any view"),
        key("? / q", "help / quit; the run goes on"),
        Line::default(),
        key("p", "pause or resume"),
        key("+ -", "one LLM lane more or less"),
        key("b", "boost the selected island ×2 for 8 epochs"),
        key("m", "mute or unmute the selected island"),
        key("f", "freeze early, asks first"),
        key("d", "drain: finish turns, pause, exit; resumable"),
        key("w", "write diagnostics"),
        Line::default(),
        key("Islands", "i one or all islands, x other axis"),
        key("Findings", "s sort"),
        key("Events", "space hold, c class, / text filter"),
        note("ESLBF: ETL, Simpson, Leakage, Baseline, Fragility"),
        Line::from(dim(
            "✓ no objection ✗ rejected ? unresolved – not applicable · none",
        )),
    ]
}
