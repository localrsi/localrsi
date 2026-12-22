//! HTTP/1.1 client for model servers on loopback.
//!
//! Loopback is the only place where plaintext is allowed (NET-06), so this is the whole plaintext
//! path; everything else goes through `reqwest` and TLS. One connection per request: dropping the
//! response closes the socket, and that is how a server learns that generation is cancelled. The
//! client needs no TLS provider, no pool, no proxy and no redirects.

use std::{io, net::SocketAddr, time::Duration};

use bytes::{Bytes, BytesMut};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    time::timeout,
};

use crate::transport::{Headers, HttpError, HttpRequest};

const HEAD_MAX: usize = 32 * 1024;
const TRAILER_MAX: usize = 8 * 1024;
const SIZE_LINE_MAX: usize = 256;
const READ_BLOCK: usize = 8 * 1024;

pub(crate) struct Response {
    pub status: u16,
    pub headers: Headers,
    pub body: Body,
}

pub(crate) struct Body {
    stream: TcpStream,
    buffer: BytesMut,
    decoder: Decoder,
}

pub(crate) async fn send(
    address: SocketAddr,
    host: &str,
    connect_timeout: Duration,
    request: HttpRequest,
) -> Result<Response, HttpError> {
    let mut stream = timeout(connect_timeout, TcpStream::connect(address))
        .await
        .map_err(|_| HttpError::Connect("connection timed out".to_owned()))?
        .map_err(|error| HttpError::Connect(error.to_string()))?;
    // Small writes must not wait for an acknowledgement. Failure costs latency only.
    let _ = stream.set_nodelay(true);
    let written = write(&mut stream, host, request).await;
    let mut buffer = BytesMut::with_capacity(READ_BLOCK);
    // A server may answer 413 or 503 and close before it has read the body, so the answer is
    // worth reading even after a failed write.
    match (read_head(&mut stream, &mut buffer).await, written) {
        (Ok((status, headers)), _) => {
            let decoder = Decoder::new(status, &headers)?;
            let body = Body {
                stream,
                buffer,
                decoder,
            };
            Ok(Response {
                status,
                headers,
                body,
            })
        }
        (Err(_), Err(error)) => Err(HttpError::Reset(error.to_string())),
        (Err(error), Ok(())) => Err(error),
    }
}

/// Takes the request by value: the body is freed as soon as it is written (ARC-20).
async fn write(stream: &mut TcpStream, host: &str, request: HttpRequest) -> io::Result<()> {
    let mut head = format!(
        "{} {} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n",
        request.method.name(),
        request.path
    );
    for (name, value) in &request.headers {
        for part in [name, ": ", value, "\r\n"] {
            head.push_str(part);
        }
    }
    if !request.body.is_empty() {
        head.push_str(&format!("Content-Length: {}\r\n", request.body.len()));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(&request.body).await?;
    stream.flush().await
}

async fn fill(stream: &mut TcpStream, buffer: &mut BytesMut) -> Result<usize, HttpError> {
    buffer.reserve(READ_BLOCK);
    stream
        .read_buf(buffer)
        .await
        .map_err(|error| HttpError::Reset(error.to_string()))
}

async fn read_head(
    stream: &mut TcpStream,
    buffer: &mut BytesMut,
) -> Result<(u16, Headers), HttpError> {
    loop {
        if let Some(end) = head_end(buffer) {
            let head = buffer.split_to(end);
            let (status, headers) = parse_head(&head)?;
            match status {
                101 => return Err(HttpError::Malformed("unexpected protocol switch")),
                100..=199 => continue,
                _ => return Ok((status, headers)),
            }
        }
        if buffer.len() > HEAD_MAX {
            return Err(HttpError::Malformed("response head is too long"));
        }
        if fill(stream, buffer).await? == 0 {
            return Err(HttpError::Reset("closed before the response".to_owned()));
        }
    }
}

/// Length of the head with its blank line. Lone `\n` is accepted (RFC 9112, section 2.2).
fn head_end(bytes: &[u8]) -> Option<usize> {
    let mut line_start = 0;
    for (at, _) in bytes.iter().enumerate().filter(|(_, b)| **b == b'\n') {
        if line_start > 0 && matches!(&bytes[line_start..at], b"" | b"\r") {
            return Some(at + 1);
        }
        line_start = at + 1;
    }
    None
}

fn parse_head(head: &[u8]) -> Result<(u16, Headers), HttpError> {
    let text = String::from_utf8_lossy(head);
    let mut lines = text.lines();
    let status_line = lines.next().unwrap_or_default();
    let mut words = status_line.split(' ');
    let version = words.next().unwrap_or_default();
    let status = words.next().filter(|code| code.len() == 3);
    let status = status.and_then(|code| code.parse().ok());
    let (Some(status), true) = (status, version.starts_with("HTTP/1.")) else {
        return Err(HttpError::Malformed("not an HTTP/1 response"));
    };
    let mut headers = Headers::default();
    for line in lines.filter(|line| !line.is_empty()) {
        let (name, value) = line
            .split_once(':')
            .ok_or(HttpError::Malformed("bad response header"))?;
        headers.add(name, value.trim());
    }
    Ok((status, headers))
}

impl Body {
    /// `None` at the end. Cancel-safe: all progress is in `self`.
    pub async fn chunk(&mut self) -> Result<Option<Bytes>, HttpError> {
        loop {
            match self.decoder.next(&mut self.buffer)? {
                Step::Data(bytes) => return Ok(Some(bytes)),
                Step::End => return Ok(None),
                Step::NeedMore => {}
            }
            if fill(&mut self.stream, &mut self.buffer).await? == 0 {
                if matches!(self.decoder, Decoder::UntilClose) {
                    self.decoder = Decoder::End;
                    return Ok(None);
                }
                return Err(HttpError::Reset("closed inside the response".to_owned()));
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Step {
    Data(Bytes),
    NeedMore,
    End,
}

/// Body framing of RFC 9112, section 6.3.
#[derive(Debug, PartialEq, Eq)]
enum Decoder {
    Length(u64),
    /// `mlx_lm.server` speaks HTTP/1.0 and marks the end by closing.
    UntilClose,
    ChunkSize,
    ChunkData(u64),
    ChunkEnd,
    Trailer(usize),
    End,
}

impl Decoder {
    fn new(status: u16, headers: &Headers) -> Result<Self, HttpError> {
        if matches!(status, 204 | 304) {
            return Ok(Self::End);
        }
        if let Some(coding) = headers.get("transfer-encoding") {
            return if coding.eq_ignore_ascii_case("chunked") {
                Ok(Self::ChunkSize)
            } else {
                Err(HttpError::Malformed("unknown transfer encoding"))
            };
        }
        match headers.get("content-length") {
            Some(length) => length
                .parse()
                .map(Self::Length)
                .map_err(|_| HttpError::Malformed("bad content length")),
            None => Ok(Self::UntilClose),
        }
    }

    fn next(&mut self, buffer: &mut BytesMut) -> Result<Step, HttpError> {
        loop {
            match self {
                Self::End | Self::Length(0) => return Ok(Step::End),
                Self::UntilClose if buffer.is_empty() => return Ok(Step::NeedMore),
                Self::UntilClose => return Ok(Step::Data(buffer.split().freeze())),
                Self::ChunkData(0) => *self = Self::ChunkEnd,
                Self::Length(left) | Self::ChunkData(left) => {
                    if buffer.is_empty() {
                        return Ok(Step::NeedMore);
                    }
                    let take = usize::try_from(*left).unwrap_or(usize::MAX);
                    let bytes = buffer.split_to(take.min(buffer.len()));
                    *left -= bytes.len() as u64;
                    return Ok(Step::Data(bytes.freeze()));
                }
                Self::ChunkSize => {
                    let Some(line) = take_line(buffer, SIZE_LINE_MAX)? else {
                        return Ok(Step::NeedMore);
                    };
                    *self = match chunk_size(&line)? {
                        0 => Self::Trailer(0),
                        size => Self::ChunkData(size),
                    };
                }
                Self::ChunkEnd => {
                    let Some(line) = take_line(buffer, 2)? else {
                        return Ok(Step::NeedMore);
                    };
                    if !line.is_empty() {
                        return Err(HttpError::Malformed("chunk is longer than its size"));
                    }
                    *self = Self::ChunkSize;
                }
                Self::Trailer(read) => {
                    let Some(line) = take_line(buffer, TRAILER_MAX)? else {
                        return Ok(Step::NeedMore);
                    };
                    *read += line.len();
                    if line.is_empty() {
                        *self = Self::End;
                    } else if *read > TRAILER_MAX {
                        return Err(HttpError::Malformed("trailer is too long"));
                    }
                }
            }
        }
    }
}

/// The next line without its end. `None` when it is not complete yet.
fn take_line(buffer: &mut BytesMut, max: usize) -> Result<Option<BytesMut>, HttpError> {
    let Some(end) = buffer.iter().take(max + 2).position(|b| *b == b'\n') else {
        return if buffer.len() > max + 1 {
            Err(HttpError::Malformed("chunk framing line is too long"))
        } else {
            Ok(None)
        };
    };
    let mut line = buffer.split_to(end + 1);
    line.truncate(end);
    if line.last() == Some(&b'\r') {
        line.truncate(end - 1);
    }
    Ok(Some(line))
}

fn chunk_size(line: &[u8]) -> Result<u64, HttpError> {
    let digits = line.split(|b| *b == b';').next().unwrap_or_default();
    std::str::from_utf8(digits.trim_ascii())
        .ok()
        // `from_str_radix` accepts a sign.
        .filter(|text| text.bytes().all(|b| b.is_ascii_hexdigit()))
        .and_then(|text| u64::from_str_radix(text, 16).ok())
        .ok_or(HttpError::Malformed("bad chunk size"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(mut decoder: Decoder, chunks: &[&[u8]]) -> Result<(Vec<u8>, bool), HttpError> {
        let mut buffer = BytesMut::new();
        let mut out = Vec::new();
        for chunk in chunks {
            buffer.extend_from_slice(chunk);
            loop {
                match decoder.next(&mut buffer)? {
                    Step::Data(bytes) => out.extend_from_slice(&bytes),
                    Step::NeedMore => break,
                    Step::End => return Ok((out, true)),
                }
            }
        }
        Ok((out, false))
    }

    #[test]
    fn chunked_bodies_decode_at_every_split() {
        let wire = b"5\r\nhello\r\n1;name=\"v\"\r\n \r\n00A\r\nworld\r\n123\r\n0\r\nX-T: 1\r\n\r\n";
        for cut in 0..=wire.len() {
            let result = decode(Decoder::ChunkSize, &[&wire[..cut], &wire[cut..]]).unwrap();
            assert_eq!(result, (b"hello world\r\n123".to_vec(), true), "cut {cut}");
        }
        let bytes: Vec<&[u8]> = wire.chunks(1).collect();
        assert!(decode(Decoder::ChunkSize, &bytes).unwrap().1);
    }

    #[test]
    fn bad_framing_is_an_error_and_never_a_panic() {
        for wire in [
            b"xyz\r\n".as_slice(),
            b"-5\r\nhello",
            b"\r\n",
            b"ffffffffffffffffff\r\n",
            b"2\r\nabc\r\n",
            &[b'1'; 400],
        ] {
            assert!(decode(Decoder::ChunkSize, &[wire]).is_err(), "{wire:?}");
        }
        // A huge size is only a counter. Nothing is allocated for it.
        let huge = decode(Decoder::ChunkSize, &[b"ffffffffffffffff\r\nab"]).unwrap();
        assert_eq!(huge, (b"ab".to_vec(), false));
    }

    #[test]
    fn heads_parse() {
        let head = b"HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\nX: a:b\r\n\r\nrest";
        let end = head_end(head).unwrap();
        assert_eq!(&head[end..], b"rest");
        let (status, headers) = parse_head(&head[..end]).unwrap();
        assert_eq!((status, headers.get("x")), (200, Some("a:b")));
        assert_eq!(head_end(b"HTTP/1.1 200 OK\r\nA: b\r\n"), None);
        for bad in [
            "HTTP/2 200\r\n\r\n",
            "ICY 200 OK\r\n\r\n",
            "HTTP/1.1 2x0 OK\r\n\r\n",
        ] {
            assert!(parse_head(bad.as_bytes()).is_err(), "{bad}");
        }
    }

    #[test]
    fn framing_follows_the_headers() {
        let with = |name: &str, value: &str| {
            let mut headers = Headers::default();
            headers.add(name, value);
            Decoder::new(200, &headers)
        };
        assert_eq!(with("Content-Length", "7").unwrap(), Decoder::Length(7));
        assert_eq!(
            with("Transfer-Encoding", "Chunked").unwrap(),
            Decoder::ChunkSize
        );
        assert_eq!(with("Server", "x").unwrap(), Decoder::UntilClose);
        assert!(with("Content-Length", "7, 8").is_err());
        assert!(with("Transfer-Encoding", "gzip, chunked").is_err());
    }
}
