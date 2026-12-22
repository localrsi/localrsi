//! Frames of the sidecar protocol, and Arrow batches cut into frames (spec `02`, section 7.2).

use arrow_array::RecordBatch;
use arrow_ipc::writer::StreamWriter;
use localrsi_types::{
    error::SidecarError,
    sidecar::{FRAME_HEADER_BYTES, FrameHeader, FrameKind, MAX_DATA_BYTES},
};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::engine::row_bytes;

/// Rows are cut so that a frame stays well below its limit. Encoding adds padding.
const TARGET_BYTES: u64 = MAX_DATA_BYTES / 2;

pub(super) fn protocol(reason: impl Into<String>) -> SidecarError {
    SidecarError::Protocol {
        reason: reason.into(),
    }
}

/// Numbers frames without gaps.
pub(super) struct FrameWriter<W> {
    io: W,
    next: u64,
}

impl<W: AsyncWrite + Unpin> FrameWriter<W> {
    pub(super) const fn new(io: W) -> Self {
        Self { io, next: 0 }
    }

    pub(super) async fn send(
        &mut self,
        kind: FrameKind,
        request_id: u32,
        payload: &[u8],
    ) -> Result<(), SidecarError> {
        if payload.len() as u64 > kind.max_payload() {
            return Err(protocol("a frame to the worker is too large"));
        }
        let header = FrameHeader {
            kind,
            request_id,
            sequence: self.next,
            payload_len: payload.len() as u64,
        };
        self.next += 1;
        let closed = |_| protocol("the worker closed the connection");
        self.io.write_all(&header.encode()).await.map_err(closed)?;
        self.io.write_all(payload).await.map_err(closed)?;
        self.io.flush().await.map_err(closed)
    }
}

/// Checks each header before memory for its payload is allocated.
pub(super) struct FrameReader<R> {
    io: R,
    next: u64,
}

impl<R: AsyncRead + Unpin> FrameReader<R> {
    pub(super) const fn new(io: R) -> Self {
        Self { io, next: 0 }
    }

    /// `None` when the worker closed the connection between two frames.
    pub(super) async fn receive(&mut self) -> Result<Option<(FrameHeader, Vec<u8>)>, SidecarError> {
        let mut raw = [0; FRAME_HEADER_BYTES];
        let mut filled = 0;
        while filled < raw.len() {
            match self.io.read(&mut raw[filled..]).await {
                Ok(0) if filled == 0 => return Ok(None),
                Ok(0) => return Err(protocol("the connection ended inside a frame")),
                Ok(read) => filled += read,
                Err(_) => return Ok(None), // reset by a worker that died
            }
        }
        let header = FrameHeader::decode(&raw)?;
        if header.sequence != self.next {
            return Err(protocol("a frame is missing or repeated"));
        }
        self.next += 1;
        let length = usize::try_from(header.payload_len)
            .map_err(|_| protocol("a payload does not fit into memory"))?;
        let mut payload = vec![0; length];
        let read = self.io.read_exact(&mut payload).await;
        read.map_err(|_| protocol("the connection ended inside a frame"))?;
        Ok(Some((header, payload)))
    }
}

/// One Arrow IPC stream as payloads. Each payload holds whole messages.
pub(super) struct Chunks {
    writer: Option<StreamWriter<Vec<u8>>>,
    /// Slices that are not encoded yet, last first.
    waiting: Vec<RecordBatch>,
}

impl Chunks {
    /// `None` without batches. All batches need one schema.
    pub(super) fn new(mut batches: Vec<RecordBatch>) -> Result<Option<Self>, SidecarError> {
        let Some(first) = batches.first() else {
            return Ok(None);
        };
        let schema = first.schema();
        if batches.iter().any(|batch| batch.schema() != schema) {
            return Err(protocol("the input batches have different schemas"));
        }
        let writer = StreamWriter::try_new(Vec::new(), &schema);
        let writer = writer.map_err(|_| protocol("the input cannot be encoded"))?;
        batches.reverse();
        Ok(Some(Self {
            writer: Some(writer),
            waiting: batches,
        }))
    }

    /// Encodes the next payload. CPU work, so it runs on a blocking thread.
    pub(super) fn next(&mut self) -> Result<Option<Vec<u8>>, SidecarError> {
        let failed = |_| protocol("the input cannot be encoded");
        let Some(writer) = &mut self.writer else {
            return Ok(None);
        };
        let Some(mut batch) = self.waiting.pop() else {
            writer.finish().map_err(failed)?;
            let rest = std::mem::take(writer.get_mut());
            self.writer = None;
            return Ok(Some(rest));
        };
        while row_bytes(&batch) > TARGET_BYTES && batch.num_rows() > 1 {
            let half = batch.num_rows() / 2;
            self.waiting
                .push(batch.slice(half, batch.num_rows() - half));
            batch = batch.slice(0, half);
        }
        writer.write(&batch).map_err(failed)?;
        let payload = std::mem::take(writer.get_mut());
        if payload.len() as u64 > MAX_DATA_BYTES {
            return Err(protocol("one row of the input does not fit into a frame"));
        }
        Ok(Some(payload))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, Int64Array, StringArray};
    use arrow_ipc::reader::StreamReader;

    use super::*;

    #[tokio::test]
    async fn frames_keep_their_order_and_their_bytes() {
        let (left, right) = tokio::io::duplex(64);
        let sending = async {
            let mut writer = FrameWriter::new(left);
            writer.send(FrameKind::Reply, 1, b"{}").await.unwrap();
            writer.send(FrameKind::Data, 1, &[7; 1_000]).await.unwrap();
            writer.send(FrameKind::Cancel, 1, b"x").await.unwrap_err();
            writer.send(FrameKind::EndOfData, 1, b"").await.unwrap();
        };
        let receiving = async {
            let mut reader = FrameReader::new(right);
            let mut seen = Vec::new();
            while let Some((header, payload)) = reader.receive().await.unwrap() {
                seen.push((header.kind, header.sequence, payload.len()));
            }
            seen
        };
        let ((), seen) = tokio::join!(sending, receiving);
        assert_eq!(
            seen,
            [
                (FrameKind::Reply, 0, 2),
                (FrameKind::Data, 1, 1_000),
                (FrameKind::EndOfData, 2, 0)
            ]
        );
    }

    #[tokio::test]
    async fn gaps_garbage_and_cut_frames_are_errors() {
        let header = |sequence, payload_len| {
            let kind = FrameKind::Reply;
            FrameHeader {
                kind,
                request_id: 1,
                sequence,
                payload_len,
            }
            .encode()
            .to_vec()
        };
        let mut oversized = header(0, 0);
        oversized[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
        for raw in [
            header(1, 0),
            header(0, 5),
            vec![0; 32],
            header(0, 0)[..20].to_vec(),
            oversized,
        ] {
            let mut reader = FrameReader::new(raw.as_slice());
            assert!(reader.receive().await.is_err());
        }
        assert!(FrameReader::new(&[][..]).receive().await.unwrap().is_none());
    }

    #[test]
    fn large_batches_become_several_frames() {
        let text = "x".repeat(1_000);
        let strings: ArrayRef = Arc::new(StringArray::from(vec![text.as_str(); 20_000]));
        let numbers: ArrayRef = Arc::new(Int64Array::from_iter_values(0..20_000));
        let batch = RecordBatch::try_from_iter([("s", strings), ("n", numbers)]).unwrap();
        let mut chunks = Chunks::new(vec![batch.clone(), batch.slice(0, 1)])
            .unwrap()
            .unwrap();
        let mut stream = Vec::new();
        let mut frames = 0;
        while let Some(payload) = chunks.next().unwrap() {
            assert!(payload.len() as u64 <= MAX_DATA_BYTES);
            stream.extend(payload);
            frames += 1;
        }
        assert!(frames > 3);
        let batches = StreamReader::try_new(stream.as_slice(), None).unwrap();
        let rows = batches
            .map(|batch| batch.unwrap().num_rows())
            .sum::<usize>();
        assert_eq!(rows, 20_001);

        let wide = "x".repeat(9 << 20);
        let wide: ArrayRef = Arc::new(StringArray::from(vec![wide.as_str()]));
        let wide = RecordBatch::try_from_iter([("s", wide)]).unwrap();
        assert!(Chunks::new(vec![wide]).unwrap().unwrap().next().is_err());
        assert!(Chunks::new(Vec::new()).unwrap().is_none());
    }
}
