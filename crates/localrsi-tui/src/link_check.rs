//! Phase 3B only: draws one frame, so that the linker keeps `ratatui` (`02` ARC-28).

use std::io;

use ratatui::{
    Terminal, TerminalOptions, Viewport,
    backend::CrosstermBackend,
    layout::Rect,
    widgets::{Block, Cell, Row, Sparkline, Table},
};

/// Renders 1,000 agent cells to memory, on a screen of 200 by 60.
pub fn frame() -> io::Result<String> {
    let area = Rect::new(0, 0, 200, 60);
    let options = TerminalOptions {
        viewport: Viewport::Fixed(area),
    };
    let mut bytes = Vec::new();
    let mut terminal = Terminal::with_options(CrosstermBackend::new(&mut bytes), options)?;
    terminal.draw(|frame| {
        let rows = (0..50)
            .map(|row| Row::new((0..20).map(move |cell| Cell::from((row * cell).to_string()))));
        let table = Table::new(rows, [6; 20]).block(Block::bordered().title("agents"));
        frame.render_widget(table, Rect::new(0, 0, 200, 52));
        let samples: Vec<u64> = (0..200).collect();
        let sparkline = Sparkline::default().data(&samples);
        frame.render_widget(sparkline, Rect::new(0, 52, 200, 8));
    })?;
    drop(terminal);
    if bytes.len() > 1_000 {
        Ok(format!("ratatui frame of {} bytes", bytes.len()))
    } else {
        Err(io::Error::other("empty frame"))
    }
}
