//! Drawing. Each panel is a list of lines for a given width; [`Canvas`] places and clips them.
//! No panel computes a rectangle, so no terminal size can make one underflow.

mod events;
mod findings;
mod islands;
mod overlay;
mod overview;
mod training;

use localrsi_types::swarm::{RunPhase, RunStatus};
use ratatui::{
    Frame,
    buffer::Buffer,
    layout::Rect,
    style::{Color, Modifier, Style},
    text::{Line, Span},
};

use crate::{
    app::{App, Overlay, Tab, Tone},
    fmt::{clip, short, words},
};

// Named ANSI colors follow the user's theme on light and dark backgrounds. Color never carries
// meaning alone: each use has a word or a symbol beside it.
const PLAIN: Style = Style::new();
const DIM: Style = Style::new().add_modifier(Modifier::DIM);
const BOLD: Style = Style::new().add_modifier(Modifier::BOLD);
const MARK: Style = Style::new().fg(Color::Cyan);
const GOOD: Style = Style::new().fg(Color::Green);
const WARN: Style = Style::new().fg(Color::Yellow);
const BAD: Style = Style::new().fg(Color::Red);
const PICKED: Style = Style::new().add_modifier(Modifier::REVERSED);

type Lines = Vec<Line<'static>>;

pub const PHASES: [RunPhase; 8] = [
    RunPhase::Connect,
    RunPhase::Seal,
    RunPhase::Profile,
    RunPhase::Scout,
    RunPhase::Challenge,
    RunPhase::Freeze,
    RunPhase::Gate,
    RunPhase::Report,
];

fn span(text: impl Into<String>, style: Style) -> Span<'static> {
    Span::styled(text.into(), style)
}

fn plain(text: impl Into<String>) -> Span<'static> {
    span(text, PLAIN)
}

fn dim(text: impl Into<String>) -> Span<'static> {
    span(text, DIM)
}

fn note(text: impl Into<String>) -> Line<'static> {
    Line::from(dim(text))
}

/// `Title ────────`
fn heading(title: &str, width: usize) -> Line<'static> {
    let rule = width.saturating_sub(title.chars().count() + 1);
    Line::from(vec![span(format!("{title} "), BOLD), dim("─".repeat(rule))])
}

/// `label` in a fixed column, then the value.
fn field(label: &str, value: impl Into<String>) -> Line<'static> {
    Line::from(vec![dim(format!("{label:<11} ")), plain(value)])
}

/// A bar of exactly `width` columns with eighths of a column.
fn meter(value: u64, full: u64, width: usize, style: Style) -> [Span<'static>; 2] {
    const PARTS: [&str; 8] = ["", "▏", "▎", "▍", "▌", "▋", "▊", "▉"];
    let share = if full == 0 {
        0.0
    } else {
        (value as f64 / full as f64).min(1.0)
    };
    let eighths = (share * width as f64 * 8.0).round() as usize;
    let whole = (eighths / 8).min(width);
    let part = PARTS.get(eighths % 8).copied().unwrap_or_default();
    let used = whole + usize::from(!part.is_empty());
    [
        span(format!("{}{part}", "█".repeat(whole)), style),
        dim("·".repeat(width.saturating_sub(used))),
    ]
}

/// First row of a list window that keeps `selected` on screen, near the middle.
fn window(selected: usize, len: usize, height: usize) -> usize {
    selected
        .saturating_sub(height / 2)
        .min(len.saturating_sub(height))
}

/// Lines at fixed places on a page that can be taller than the screen.
#[derive(Default)]
struct Canvas {
    items: Vec<(usize, usize, usize, Line<'static>)>,
    height: usize,
}

impl Canvas {
    /// Returns the row below the last line.
    fn put(&mut self, x: usize, y: usize, width: usize, lines: Lines) -> usize {
        let end = y + lines.len();
        self.items.extend(
            lines
                .into_iter()
                .enumerate()
                .map(|(row, line)| (x, y + row, width, line)),
        );
        self.height = self.height.max(end);
        end
    }

    /// Clamps `scroll` to the page.
    fn draw(&self, buffer: &mut Buffer, area: Rect, scroll: &mut usize) {
        let overflows = self.height > usize::from(area.height);
        // The last row then tells where the screen is on the page, and covers no data.
        let height = usize::from(area.height).saturating_sub(usize::from(overflows));
        *scroll = (*scroll).min(self.height.saturating_sub(height));
        for (x, y, width, line) in &self.items {
            let Some(row) = y.checked_sub(*scroll).filter(|row| *row < height) else {
                continue;
            };
            let room = usize::from(area.width).saturating_sub(*x).min(*width);
            // Both are below the size of `area`, so they fit in `u16`.
            put_line(
                buffer,
                area.x + (*x).min(usize::from(area.width)) as u16,
                area.y + row as u16,
                room as u16,
                line,
            );
        }
        if overflows && height > 0 {
            let text = format!(
                "lines {}-{} of {}",
                *scroll + 1,
                *scroll + height,
                self.height
            );
            put_line(
                buffer,
                area.x,
                area.bottom() - 1,
                area.width,
                &heading(&text, usize::from(area.width)),
            );
        }
    }
}

/// Clips to `width` columns, with `…` when something was cut.
fn put_line(buffer: &mut Buffer, x: u16, y: u16, width: u16, line: &Line<'_>) {
    if width == 0 {
        return;
    }
    buffer.set_line(x, y, line, width);
    if line.width() > usize::from(width)
        && let Some(cell) = buffer.cell_mut((x + width - 1, y))
    {
        cell.set_symbol("…");
    }
}

pub fn draw(frame: &mut Frame<'_>, app: &mut App) {
    let area = frame.area();
    let buffer = frame.buffer_mut();
    if area.width < 16 || area.height < 4 {
        if !area.is_empty() {
            let line = Line::from(format!("{} {}x{}", "too small", area.width, area.height));
            put_line(buffer, area.x, area.y, area.width, &line);
        }
        return;
    }
    let row = |y| Rect::new(area.x, y, area.width, 1);
    draw_tabs(buffer, row(area.y), app);
    draw_phase(buffer, row(area.y + 1), app);
    let body = Rect::new(area.x, area.y + 2, area.width, area.height - 3);
    match app.tab {
        Tab::Overview => overview::draw(buffer, body, app),
        Tab::Islands => islands::draw(buffer, body, app),
        Tab::Findings => findings::draw(buffer, body, app),
        Tab::Training => training::draw(buffer, body, app),
        Tab::Events => events::draw(buffer, body, app),
    }
    draw_footer(buffer, row(area.bottom() - 1), app);
    overlay::draw(buffer, area, app);
}

fn draw_tabs(buffer: &mut Buffer, area: Rect, app: &App) {
    let width = usize::from(area.width);
    let mut spans = Vec::new();
    // Titles if they fit, else only the title of the open tab.
    let roomy = width >= 62;
    for (at, tab) in Tab::ALL.iter().enumerate() {
        let text = if roomy || *tab == app.tab {
            format!(" {} {} ", at + 1, tab.title())
        } else {
            format!(" {} ", at + 1)
        };
        spans.push(span(text, if *tab == app.tab { PICKED } else { PLAIN }));
    }
    let line = Line::from(spans);
    put_line(buffer, area.x, area.y, area.width, &line);
    let owner = if app.live { "live" } else { "read-only" };
    let id = format!("run {} {owner}", short(&app.run_id));
    if line.width() + id.len() + 2 <= width {
        let x = area.right() - id.len() as u16;
        buffer.set_stringn(x, area.y, &id, id.len(), DIM);
    }
}

fn status_mark(status: RunStatus) -> Span<'static> {
    let (mark, style) = match status {
        RunStatus::Running => ("▶", GOOD),
        RunStatus::Paused => ("‖", WARN),
        RunStatus::Completed => ("✓", GOOD),
        RunStatus::Failed => ("✗", BAD),
        RunStatus::Cancelled => ("■", WARN),
    };
    span(format!("{mark} {}", words(&status)), style)
}

fn draw_phase(buffer: &mut Buffer, area: Rect, app: &App) {
    let phase = app.snapshot.phase;
    let mut spans = vec![plain(" "), status_mark(app.snapshot.status), plain("  ")];
    if area.width >= 90 {
        for (at, step) in PHASES.iter().enumerate() {
            if at > 0 {
                spans.push(dim(" › "));
            }
            let name = format!("{step:?}");
            spans.push(if *step == phase {
                span(format!("[{name}]"), MARK.add_modifier(Modifier::BOLD))
            } else if *step < phase {
                plain(name)
            } else {
                dim(name)
            });
        }
    } else {
        let at = PHASES.iter().position(|p| *p == phase).unwrap_or(0) + 1;
        spans.push(span(format!("{phase:?}"), BOLD));
        spans.push(dim(format!(" phase {at}/{}", PHASES.len())));
    }
    if app.live {
        spans.push(dim(format!("  epoch {}", app.snapshot.epoch)));
    }
    put_line(buffer, area.x, area.y, area.width, &Line::from(spans));
}

fn draw_footer(buffer: &mut Buffer, area: Rect, app: &App) {
    let line = if app.overlay == Overlay::Filter {
        Line::from(vec![
            span(" filter: ", BOLD),
            plain(app.log.needle()),
            span("▏", MARK),
            dim("  Enter keep · Esc clear"),
        ])
    } else if let Some(banner) = &app.banner {
        let (mark, style) = match banner.tone {
            Tone::Info => ("›", BOLD),
            Tone::Good => ("✓", GOOD.add_modifier(Modifier::BOLD)),
            Tone::Bad => ("!", BAD.add_modifier(Modifier::BOLD)),
        };
        Line::from(span(format!(" {mark} {}", banner.text), style))
    } else if let Some(error) = &app.store.error {
        Line::from(span(format!(" ! store: {error}"), WARN))
    } else {
        let tab = match app.tab {
            Tab::Overview => "j/k scroll",
            Tab::Islands => "j/k island · i filter · x axis",
            Tab::Findings => "j/k select · s sort",
            Tab::Training => "j/k scroll",
            Tab::Events => "space hold · G tail · c class · / filter",
        };
        let steer = if app.live && app.snapshot.phase >= RunPhase::Freeze {
            "  p pause · d drain"
        } else if app.live {
            "  p pause · +/- lanes · b boost · m mute · f freeze · d drain"
        } else {
            ""
        };
        Line::from(dim(format!(" ? help · q quit · {tab}{steer}")))
    };
    put_line(buffer, area.x, area.y, area.width, &line);
}

/// Text in at most `width` columns as a styled span.
fn clipped(text: &str, width: usize, style: Style) -> Span<'static> {
    span(clip(text, width).into_owned(), style)
}
