//! Incremental `text/event-stream` parser with fixed limits.

use std::collections::VecDeque;

/// One line. A frame with the arguments of a whole tool call fits.
const LINE_MAX: usize = 1024 * 1024;
/// All `data:` lines of one event.
const EVENT_MAX: usize = 2 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Event {
    /// Empty for the default type.
    pub name: String,
    pub data: String,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct TooLong;

/// Accepts `\n`, `\r\n` and `\r`, a leading byte order mark, comments and unknown fields. Bytes
/// are decoded per line, so a character split over two chunks is whole again.
#[derive(Default)]
pub(crate) struct Parser {
    line: Vec<u8>,
    name: String,
    data: String,
    has_data: bool,
    /// The last chunk ended with `\r`, so a leading `\n` belongs to it.
    after_cr: bool,
    past_first_line: bool,
}

impl Parser {
    pub fn push(&mut self, mut bytes: &[u8], out: &mut VecDeque<Event>) -> Result<(), TooLong> {
        if self.after_cr && !bytes.is_empty() {
            self.after_cr = false;
            bytes = bytes.strip_prefix(b"\n").unwrap_or(bytes);
        }
        while let Some(end) = bytes.iter().position(|b| matches!(b, b'\n' | b'\r')) {
            self.extend(&bytes[..end])?;
            let cr = bytes[end] == b'\r';
            bytes = &bytes[end + 1..];
            if cr {
                if bytes.is_empty() {
                    self.after_cr = true;
                }
                bytes = bytes.strip_prefix(b"\n").unwrap_or(bytes);
            }
            self.end_line(out)?;
        }
        self.extend(bytes)
    }

    /// Some servers close the connection without the last blank line.
    pub fn finish(&mut self, out: &mut VecDeque<Event>) -> Result<(), TooLong> {
        if !self.line.is_empty() {
            self.end_line(out)?;
        }
        self.dispatch(out);
        Ok(())
    }

    fn extend(&mut self, bytes: &[u8]) -> Result<(), TooLong> {
        if self.line.len() + bytes.len() > LINE_MAX {
            return Err(TooLong);
        }
        self.line.extend_from_slice(bytes);
        Ok(())
    }

    fn end_line(&mut self, out: &mut VecDeque<Event>) -> Result<(), TooLong> {
        let line = std::mem::take(&mut self.line);
        let mut bytes = line.as_slice();
        if !std::mem::replace(&mut self.past_first_line, true) {
            bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
        }
        if bytes.is_empty() {
            self.dispatch(out);
        } else {
            self.field(&String::from_utf8_lossy(bytes))?;
        }
        // Keep the allocation for the next line.
        self.line = line;
        self.line.clear();
        Ok(())
    }

    fn field(&mut self, line: &str) -> Result<(), TooLong> {
        let (field, value) = line.split_once(':').unwrap_or((line, ""));
        let value = value.strip_prefix(' ').unwrap_or(value);
        match field {
            "event" => value.clone_into(&mut self.name),
            // Older `llama-server` versions send `error: {...}` instead of an event.
            "data" | "error" => {
                if self.data.len() + value.len() + 1 > EVENT_MAX {
                    return Err(TooLong);
                }
                if std::mem::replace(&mut self.has_data, true) {
                    self.data.push('\n');
                }
                self.data.push_str(value);
                if field == "error" {
                    field.clone_into(&mut self.name);
                }
            }
            // A comment has an empty field name.
            _ => {}
        }
        Ok(())
    }

    fn dispatch(&mut self, out: &mut VecDeque<Event>) {
        let name = std::mem::take(&mut self.name);
        let data = std::mem::take(&mut self.data);
        if std::mem::take(&mut self.has_data) {
            out.push_back(Event { name, data });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(chunks: &[&[u8]]) -> Vec<(String, String)> {
        let mut parser = Parser::default();
        let mut out = VecDeque::new();
        for chunk in chunks {
            parser.push(chunk, &mut out).unwrap();
        }
        parser.finish(&mut out).unwrap();
        out.into_iter().map(|e| (e.name, e.data)).collect()
    }

    #[test]
    fn every_split_gives_the_same_events() {
        let text = "\u{feff}: keepalive 1/2\r\n\r\ndata: naïve 日本\r\n\r\nevent: error\rdata:a\rdata: b\r\r\
                    id: 7\nretry\ndata\n\ndata: 🎉\n\ndata: [DONE]"
            .as_bytes();
        let expected: Vec<(String, String)> = [
            ("", "naïve 日本"),
            ("error", "a\nb"),
            ("", ""),
            ("", "🎉"),
            ("", "[DONE]"),
        ]
        .map(|(name, data)| (name.to_owned(), data.to_owned()))
        .into();
        assert_eq!(parse(&[text]), expected);
        for cut in 0..=text.len() {
            assert_eq!(parse(&[&text[..cut], &text[cut..]]), expected, "cut {cut}");
        }
        let bytes: Vec<&[u8]> = text.chunks(1).collect();
        assert_eq!(parse(&bytes), expected);
    }

    #[test]
    fn a_line_without_end_is_refused_at_the_limit() {
        let mut parser = Parser::default();
        let mut out = VecDeque::new();
        let block = [b'x'; 4096];
        let mut pushed = 0;
        while parser.push(&block, &mut out).is_ok() {
            pushed += block.len();
            assert!(pushed <= LINE_MAX);
        }
        assert!(parser.line.capacity() <= 2 * LINE_MAX && out.is_empty());
    }

    #[test]
    fn an_event_without_end_is_refused_at_the_limit() {
        let mut parser = Parser::default();
        let mut out = VecDeque::new();
        let line = format!("data: {}\n", "x".repeat(1000));
        let accepted = (0..10_000)
            .take_while(|_| parser.push(line.as_bytes(), &mut out).is_ok())
            .count();
        assert!((2000..2200).contains(&accepted), "{accepted}");
    }

    #[test]
    fn llama_cpp_error_field_is_an_event() {
        assert_eq!(
            parse(&[b"error: {\"code\":500}\n\n"]),
            [("error".to_owned(), "{\"code\":500}".to_owned())]
        );
    }
}
