"""Sidecar frames of `02` section 7.2 and `localrsi_types::sidecar`, byte for byte.

32-byte little-endian header, then the payload:

| Offset | Size | Field |
| :--- | :--- | :--- |
| 0 | 4 | magic `LRSI` |
| 4 | 2 | protocol version, 1 |
| 6 | 1 | kind |
| 7 | 1 | flags, 0 |
| 8 | 4 | request ID, 0 for connection-level frames |
| 12 | 4 | reserved, 0 |
| 16 | 8 | sequence number, gapless from 0 per direction |
| 24 | 8 | payload length |

The length is checked against the limit of its kind before any payload memory is allocated. A bad
magic, version, flag, reserved word, kind, sequence gap or length raises `FrameError`, and the
caller closes the connection.

`raw_bytes_v2` (09, section B.3.6) packs corpus documents into `Data` payloads until
`localrsi_types::columns` has an Arrow corpus schema. Version 2 carries the source group of every
document (finding 11d, High: the wire discarded groups).
"""

from __future__ import annotations

import select
import socket
import struct
import threading
import time
from collections.abc import Iterable, Iterator
from typing import NamedTuple

from .eval_gate import MAX_GROUP_BYTES, PARTITION_TAGS, Document

MAGIC = b"LRSI"
VERSION = 1
HEADER = struct.Struct("<4sHBBIIQQ")
HEADER_BYTES = HEADER.size  # 32

HELLO, WELCOME, REQUEST, DATA, FILE, END_OF_DATA, REPLY, HEARTBEAT, CANCEL, SHUTDOWN = range(1, 11)
NAMES = {
    HELLO: "hello", WELCOME: "welcome", REQUEST: "request", DATA: "data", FILE: "file",
    END_OF_DATA: "end_of_data", REPLY: "reply", HEARTBEAT: "heartbeat", CANCEL: "cancel",
    SHUTDOWN: "shutdown",
}  # fmt: skip
MAX_CONTROL_BYTES = 1024 * 1024
MAX_DATA_BYTES = 8 * 1024 * 1024
EMPTY_KINDS = (END_OF_DATA, CANCEL, SHUTDOWN)

TAG_PARTITIONS = {tag: name for name, tag in PARTITION_TAGS.items()}


class FrameError(Exception):
    """Protocol violation. The connection must be closed."""


def max_payload(kind: int) -> int:
    if kind == DATA:
        return MAX_DATA_BYTES
    if kind in EMPTY_KINDS:
        return 0
    return MAX_CONTROL_BYTES


def encode_header(kind: int, request_id: int, sequence: int, length: int) -> bytes:
    if kind not in NAMES:
        raise FrameError("unknown frame kind")
    if length > max_payload(kind):
        raise FrameError("payload exceeds the limit for its kind")
    return HEADER.pack(MAGIC, VERSION, kind, 0, request_id, 0, sequence, length)


def decode_header(raw: bytes) -> tuple[int, int, int, int]:
    """(kind, request_id, sequence, payload_len), every field validated."""
    if len(raw) != HEADER_BYTES:
        raise FrameError("short header")
    magic, version, kind, flags, request_id, reserved, sequence, length = HEADER.unpack(raw)
    if magic != MAGIC:
        raise FrameError("bad magic")
    if version != VERSION:
        raise FrameError("unsupported protocol version")
    if flags != 0 or reserved != 0:
        raise FrameError("reserved bits are set")
    if kind not in NAMES:
        raise FrameError("unknown frame kind")
    if length > max_payload(kind):
        raise FrameError("payload exceeds the limit for its kind")
    return kind, request_id, sequence, length


FRAME_SECONDS = 60.0  # a whole frame, header to last payload byte, must arrive within this
WRITE_SECONDS = 60.0  # a whole frame must be written within this (`sendall` with a timeout)


class Connection:
    """One framed stream. Sends are serialized by a lock, because the heartbeat thread sends too.
    Sequence numbers are checked in both directions.

    Deadlines are absolute per frame (finding 11c, High): a read waits with `select` for at most
    the time left until `FRAME_SECONDS` after the frame began, so a peer that trickles one byte
    at a time cannot hold the worker. A send has ONE absolute deadline, the caller's or
    `write_seconds` from now, which bounds both the wait for the send lock and the write itself
    (finding 11d, Medium: lock acquisition was unbounded). A send that misses it leaves the
    stream in an unknown state; the caller must close the connection."""

    def __init__(
        self, sock: socket.socket, frame_seconds: float = FRAME_SECONDS, write_seconds: float = WRITE_SECONDS
    ) -> None:
        self.sock = sock
        self.frame_seconds = frame_seconds
        self.write_seconds = write_seconds
        self._send_lock = threading.Lock()
        self._send_seq = 0
        self._recv_seq = 0
        sock.settimeout(write_seconds)

    def send(
        self, kind: int, request_id: int = 0, payload: bytes = b"", deadline: float | None = None
    ) -> None:
        """`deadline` is a `time.monotonic()` instant; without it the send has `write_seconds`."""
        limit = time.monotonic() + self.write_seconds
        deadline = limit if deadline is None else min(deadline, limit)
        if not self._send_lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            raise FrameError("send deadline exceeded while waiting for the stream")
        try:
            header = encode_header(kind, request_id, self._send_seq, len(payload))
            left = deadline - time.monotonic()
            if left <= 0:
                raise FrameError("send deadline exceeded")
            self.sock.settimeout(left)
            self.sock.sendall(header + payload)
            self._send_seq += 1
        finally:
            self._send_lock.release()

    def _read_exact(self, n: int, deadline: float, started: bool) -> bytes | None:
        chunks, got = [], 0
        while got < n:
            left = deadline - time.monotonic()
            if left <= 0:
                raise FrameError("frame deadline exceeded")
            readable, _, _ = select.select([self.sock], [], [], left)
            if not readable:
                raise FrameError("frame deadline exceeded")
            chunk = self.sock.recv(min(n - got, 1 << 20))
            if not chunk:
                if got == 0 and not started:
                    return None
                raise FrameError("connection closed inside a frame")
            chunks.append(chunk)
            got += len(chunk)
        return b"".join(chunks)

    def recv(self) -> tuple[int, int, bytes] | None:
        """Next frame, or None at a clean end of stream. ONE deadline, set before the header is read,
        covers the header and the whole payload."""
        deadline = time.monotonic() + self.frame_seconds
        raw = self._read_exact(HEADER_BYTES, deadline, started=False)
        if raw is None:
            return None
        kind, request_id, sequence, length = decode_header(raw)
        if sequence != self._recv_seq:
            raise FrameError("gap in sequence numbers")
        self._recv_seq += 1
        payload = self._read_exact(length, deadline, started=True) if length else b""
        if payload is None:
            raise FrameError("connection closed inside a frame")
        return kind, request_id, payload

    def close(self) -> None:
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


# ---- raw_bytes_v2 ---------------------------------------------------------------------------
#
# One record after another:  u8 partition tag | u32 id length | id | u16 domain length | domain |
#                            u16 group length | group | u64 document length | document bytes.
# All little-endian. A group length of 0 means "no source group". `corpus.rs` writes the same bytes.

_REC_ID = struct.Struct("<BI")
_REC_SHORT = struct.Struct("<H")
_REC_LEN = struct.Struct("<Q")
MAX_ID_BYTES = 4096  # `corpus.MAX_ID_BYTES`
MAX_DOMAIN_BYTES = 64  # `corpus.MAX_DOMAIN_BYTES`


def encode_record(partition: str, doc: Document) -> bytes:
    doc_id, domain = doc.doc_id.encode("utf-8"), doc.domain.encode("utf-8")
    group = b"" if doc.group is None else doc.group.encode("utf-8")
    if not 1 <= len(doc_id) <= MAX_ID_BYTES or len(domain) > MAX_DOMAIN_BYTES or len(group) > MAX_GROUP_BYTES:
        raise FrameError("a document ID, domain or group is too long")
    return b"".join(
        [
            _REC_ID.pack(PARTITION_TAGS[partition], len(doc_id)),
            doc_id,
            _REC_SHORT.pack(len(domain)),
            domain,
            _REC_SHORT.pack(len(group)),
            group,
            _REC_LEN.pack(len(doc.data)),
            doc.data,
        ]
    )


def pack_documents(parts: dict[str, Iterable[Document]], limit: int = MAX_DATA_BYTES) -> Iterator[bytes]:
    """`Data` payloads of whole records, each at most `limit` bytes. A document larger than one
    payload is refused; the host passes those through a `File` frame instead (`02` section 7.3)."""
    buffer = bytearray()
    for partition, docs in parts.items():
        for doc in docs:
            record = encode_record(partition, doc)
            if len(record) > limit:
                raise FrameError(f"document {doc.doc_id!r} does not fit one Data frame")
            if len(buffer) + len(record) > limit:
                yield bytes(buffer)
                buffer.clear()
            buffer += record
    if buffer:
        yield bytes(buffer)


class RawRecord(NamedTuple):
    """One decoded record header. `encoded` is every byte of the record on the wire: tag, lengths,
    ID, domain, group and data. The data is not copied until `document()` is called."""

    partition: str
    doc_id: str
    domain: str
    group: str | None
    start: int
    length: int
    encoded: int

    def document(self, payload: bytes) -> Document:
        return Document(self.doc_id, payload[self.start : self.start + self.length], self.domain, self.group)


def _text(payload: bytes, i: int, n: int, what: str) -> str:
    try:
        return payload[i : i + n].decode("utf-8")
    except UnicodeDecodeError:
        raise FrameError(f"a record {what} is not UTF-8") from None


def iter_records(payload: bytes) -> Iterator[RawRecord]:
    """Decodes one record header at a time, so the caller charges its budget BEFORE the document is
    built (finding 11d, High: the whole frame was decoded first). Metadata lengths are bounded
    here: an ID of 1 to `MAX_ID_BYTES`, a domain of at most `MAX_DOMAIN_BYTES` and a group of at
    most `MAX_GROUP_BYTES` bytes, all UTF-8."""
    i, n = 0, len(payload)
    while i < n:
        begin = i
        if i + _REC_ID.size > n:
            raise FrameError("truncated record")
        tag, id_len = _REC_ID.unpack_from(payload, i)
        i += _REC_ID.size
        if tag not in TAG_PARTITIONS:
            raise FrameError("unknown partition tag")
        if not 1 <= id_len <= MAX_ID_BYTES:
            raise FrameError("a record ID has an invalid length")
        if i + id_len + _REC_SHORT.size > n:
            raise FrameError("truncated record")
        doc_id = _text(payload, i, id_len, "ID")
        i += id_len
        (dom_len,) = _REC_SHORT.unpack_from(payload, i)
        i += _REC_SHORT.size
        if dom_len > MAX_DOMAIN_BYTES:
            raise FrameError("a record domain is too long")
        if i + dom_len + _REC_SHORT.size > n:
            raise FrameError("truncated record")
        domain = _text(payload, i, dom_len, "domain")
        i += dom_len
        (group_len,) = _REC_SHORT.unpack_from(payload, i)
        i += _REC_SHORT.size
        if group_len > MAX_GROUP_BYTES:
            raise FrameError("a record group is too long")
        if i + group_len + _REC_LEN.size > n:
            raise FrameError("truncated record")
        group = _text(payload, i, group_len, "group") if group_len else None
        i += group_len
        (length,) = _REC_LEN.unpack_from(payload, i)
        i += _REC_LEN.size
        if length > n - i:
            raise FrameError("truncated record")
        yield RawRecord(
            TAG_PARTITIONS[tag], doc_id, domain or "default", group, i, length, i + length - begin
        )
        i += length


def unpack_documents(payload: bytes) -> list[tuple[str, Document]]:
    return [(r.partition, r.document(payload)) for r in iter_records(payload)]
