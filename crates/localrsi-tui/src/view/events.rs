//! Event log and the observatory's own numbers.

use ratatui::{buffer::Buffer, layout::Rect, style::Style, text::Line};

use super::{BAD, BOLD, Canvas, DIM, Lines, MARK, PLAIN, WARN, dim, heading, note, plain, span};
use crate::{
    app::App,
    events::Class,
    fmt::{clock, count},
};

const fn class_style(class: Class) -> Style {
    match class {
        Class::Error => BAD,
        Class::Control => WARN,
        Class::Vault => MARK,
        Class::Agent | Class::Archive => DIM,
        Class::Run | Class::Finding => PLAIN,
    }
}

pub fn draw(buffer: &mut Buffer, area: Rect, app: &mut App) {
    let width = usize::from(area.width);
    let height = usize::from(area.height);
    let mut lines: Lines = vec![heading("Events", width), state_line(app)];
    if height >= 12 {
        lines.push(diagnostics(app));
    }
    let rows = height.saturating_sub(lines.len());
    if app.log.matching() == 0 {
        lines.push(note(if app.log.is_empty() {
            "No events yet."
        } else {
            "No event passes the filter."
        }));
    }
    let wide = width >= 60;
    for row in app.log.page(rows) {
        let mut spans = Vec::new();
        if wide {
            spans.push(dim(format!("{} {:>7} ", clock(row.at), row.seq)));
        }
        spans.push(span(
            format!("{:<8}", row.class.label()),
            class_style(row.class),
        ));
        spans.push(plain(row.text.clone()));
        lines.push(Line::from(spans));
    }
    let mut canvas = Canvas::default();
    canvas.put(0, 0, width, lines);
    canvas.draw(buffer, area, &mut 0);
}

fn state_line(app: &App) -> Line<'static> {
    let log = &app.log;
    let mut spans = vec![if log.is_following() {
        span("▶ following", MARK)
    } else {
        span(format!("‖ held, {} below", log.below()), WARN.patch(BOLD))
    }];
    spans.push(dim(format!(
        "  {} of {} rows",
        count(log.matching() as u64),
        count(log.len() as u64)
    )));
    if let Some(class) = log.class() {
        spans.push(plain(format!("  class {}", class.label())));
    }
    if !log.needle().is_empty() {
        spans.push(plain(format!("  text \"{}\"", log.needle())));
    }
    Line::from(spans)
}

fn diagnostics(app: &App) -> Line<'static> {
    let mut text = format!(
        "seq {}  snapshot {}  frame p50 < {} µs, p99 < {} µs",
        app.snapshot.seq,
        clock(app.snapshot.at),
        app.frames.quantile(50),
        app.frames.quantile(99)
    );
    if app.waiting_commands() > 0 {
        text.push_str(&format!("  {} commands waiting", app.waiting_commands()));
    }
    if app.missed_events > 0 {
        text.push_str(&format!("  {} events unavailable", app.missed_events));
    }
    note(text)
}
