//! Wire protocol between the Rust core and local worker processes.
//!
//! Every frame is a 32-byte little-endian header followed by `payload_len` bytes:
//!
//! | offset | size | field |
//! |---|---|---|
//! | 0 | 4 | magic `LRSI` |
//! | 4 | 2 | protocol version |
//! | 6 | 1 | frame kind |
//! | 7 | 1 | flags, must be 0 in version 1 |
//! | 8 | 4 | request ID; 0 for connection-level frames |
//! | 12 | 4 | reserved, must be 0 |
//! | 16 | 8 | sequence number, gapless from 0 per direction |
//! | 24 | 8 | payload length |

use std::pin::Pin;

use arrow_array::RecordBatch;
use async_trait::async_trait;
use futures_core::Stream;
use serde::{Deserialize, Serialize};

use crate::{
    error::{ErrorReport, SidecarError},
    id::ContentHash,
    num::FiniteF64,
    specialize::{PreflightReport, TaskKind, TrainEvent, TrainRequest, TrainingCheckpoint},
    verify::MetricKind,
};

pub const FRAME_MAGIC: [u8; 4] = *b"LRSI";
pub const FRAME_HEADER_BYTES: usize = 32;
pub const MAX_CONTROL_BYTES: u64 = 1024 * 1024;
pub const MAX_DATA_BYTES: u64 = 8 * 1024 * 1024;
/// Payload totals above this are passed as a file, not over the socket.
pub const FILE_HANDOFF_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FrameKind {
    /// Worker to core, first frame. JSON [`SidecarHello`].
    Hello = 1,
    /// Core to worker. JSON [`SidecarWelcome`].
    Welcome = 2,
    /// Core to worker. JSON [`SidecarRequest`].
    Request = 3,
    /// Either way. One or more whole Arrow IPC stream messages.
    Data = 4,
    /// Either way. JSON [`FileHandoff`]: an Arrow IPC file to memory-map.
    File = 5,
    /// Either way. Empty: no more input for this request.
    EndOfData = 6,
    /// Worker to core. JSON [`SidecarReply`]; `Done` and `Failed` end the request.
    Reply = 7,
    /// Worker to core every second, also while computing. JSON [`SidecarHeartbeat`].
    Heartbeat = 8,
    /// Core to worker. Empty: stop this request at the next safe point.
    Cancel = 9,
    /// Core to worker. Empty: exit 0 within the grace period.
    Shutdown = 10,
}

impl FrameKind {
    #[must_use]
    pub const fn from_u8(value: u8) -> Option<Self> {
        Some(match value {
            1 => Self::Hello,
            2 => Self::Welcome,
            3 => Self::Request,
            4 => Self::Data,
            5 => Self::File,
            6 => Self::EndOfData,
            7 => Self::Reply,
            8 => Self::Heartbeat,
            9 => Self::Cancel,
            10 => Self::Shutdown,
            _ => return None,
        })
    }

    #[must_use]
    pub const fn max_payload(self) -> u64 {
        match self {
            Self::Data => MAX_DATA_BYTES,
            Self::EndOfData | Self::Cancel | Self::Shutdown => 0,
            _ => MAX_CONTROL_BYTES,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    pub kind: FrameKind,
    pub request_id: u32,
    pub sequence: u64,
    pub payload_len: u64,
}

impl FrameHeader {
    #[must_use]
    pub fn encode(&self) -> [u8; FRAME_HEADER_BYTES] {
        let mut out = [0u8; FRAME_HEADER_BYTES];
        out[0..4].copy_from_slice(&FRAME_MAGIC);
        out[4..6].copy_from_slice(&(crate::schema::SIDECAR_PROTOCOL as u16).to_le_bytes());
        out[6] = self.kind as u8;
        out[8..12].copy_from_slice(&self.request_id.to_le_bytes());
        out[16..24].copy_from_slice(&self.sequence.to_le_bytes());
        out[24..32].copy_from_slice(&self.payload_len.to_le_bytes());
        out
    }

    /// Validates every field, including the size limit, before any payload is allocated.
    pub fn decode(raw: &[u8; FRAME_HEADER_BYTES]) -> Result<Self, SidecarError> {
        let bad = |reason: &str| SidecarError::Protocol {
            reason: reason.to_owned(),
        };
        let [
            m0,
            m1,
            m2,
            m3,
            v0,
            v1,
            kind,
            flags,
            r0,
            r1,
            r2,
            r3,
            z0,
            z1,
            z2,
            z3,
            rest @ ..,
        ] = *raw;
        let [
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            s7,
            l0,
            l1,
            l2,
            l3,
            l4,
            l5,
            l6,
            l7,
        ] = rest;
        if [m0, m1, m2, m3] != FRAME_MAGIC {
            return Err(bad("bad magic"));
        }
        if u32::from(u16::from_le_bytes([v0, v1])) != crate::schema::SIDECAR_PROTOCOL {
            return Err(bad("unsupported protocol version"));
        }
        if flags != 0 || [z0, z1, z2, z3] != [0; 4] {
            return Err(bad("reserved bits are set"));
        }
        let kind = FrameKind::from_u8(kind).ok_or_else(|| bad("unknown frame kind"))?;
        let payload_len = u64::from_le_bytes([l0, l1, l2, l3, l4, l5, l6, l7]);
        if payload_len > kind.max_payload() {
            return Err(bad("payload exceeds the limit for its kind"));
        }
        Ok(Self {
            kind,
            request_id: u32::from_le_bytes([r0, r1, r2, r3]),
            sequence: u64::from_le_bytes([s0, s1, s2, s3, s4, s5, s6, s7]),
            payload_len,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarKind {
    RlvrMlx,
    RlvrCuda,
    MlZoo,
    /// `localrsi` re-executed to run `monty`. Uses the same framing over stdin/stdout.
    Sandbox,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarHello {
    pub kind: SidecarKind,
    pub worker_version: String,
    /// The one-time token read from stdin, hex.
    pub token: String,
    pub pid: u32,
    /// Library versions for the receipt, e.g. `mlx=0.31.0`. Sorted.
    pub libraries: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarWelcome {
    pub memory_limit_bytes: u64,
    pub heartbeat_ms: u64,
    pub seed: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarHeartbeat {
    pub resident_bytes: u64,
    /// Framework-reported GPU or unified memory in use.
    pub accelerator_bytes: u64,
    pub busy: bool,
}

/// An Arrow IPC file inside the run's private directory. The receiver verifies the hash,
/// maps it read-only and never writes to it. The sender deletes it after `Done`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileHandoff {
    pub path: String,
    pub bytes: u64,
    pub hash: ContentHash,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum SidecarRequest {
    Preflight {
        train: Box<TrainRequest>,
    },
    /// Offline methods send the dataset as input data, in
    /// [`train_batch_schema`](crate::columns::train_batch_schema).
    Train {
        train: Box<TrainRequest>,
        resume: Option<Box<TrainingCheckpoint>>,
    },
    /// Online methods: one scored rollout batch as input data, one optimizer step with the
    /// `beta` the core's KL controller chose. Same schema as `Train`.
    TrainStep {
        step: u64,
        kl_beta: FiniteF64,
    },
    /// Token log-probabilities under the current adapter, for the drift check (TR-42) and
    /// stale batches. Input: `tokens`, `loss_mask`. Output: `logprobs`.
    ScoreTokens {
        adapter_version: u64,
    },
    /// Input data: features plus `label`.
    FitTabular {
        task: TaskKind,
        metric: MetricKind,
        model: TabularModel,
        seed: u64,
    },
    /// Input data: features. Output data:
    /// [`prediction_schema`](crate::columns::prediction_schema).
    PredictTabular {
        artifact: ContentHash,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TabularModel {
    LightGbm,
    TabPfnV2,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SidecarReply {
    Preflight { report: PreflightReport },
    Train { event: Box<TrainEvent> },
    Fitted { artifact: ContentHash, path: String },
    Done,
    Failed { error: ErrorReport },
}

/// One item of a response, in arrival order.
#[derive(Debug, Clone)]
pub enum SidecarItem {
    Reply(SidecarReply),
    Batch(RecordBatch),
}

pub type SidecarStream =
    Pin<Box<dyn Stream<Item = Result<SidecarItem, SidecarError>> + Send + 'static>>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarSpec {
    pub kind: SidecarKind,
    pub memory_limit_bytes: u64,
    pub startup_timeout_ms: u64,
    pub shutdown_grace_ms: u64,
    pub seed: u64,
}

/// Starts workers on first use and supervises them. Implemented in `localrsi-data-fabric`.
#[async_trait]
pub trait SidecarHost: Send + Sync {
    async fn open(&self, spec: SidecarSpec) -> Result<Box<dyn SidecarSession>, SidecarError>;
}

/// One worker process. One request at a time, enforced by `&mut self`.
#[async_trait]
pub trait SidecarSession: Send {
    fn hello(&self) -> &SidecarHello;

    /// `deadline_ms` bounds the gap between replies, not the total duration.
    async fn call(
        &mut self,
        request: SidecarRequest,
        input: Vec<RecordBatch>,
        deadline_ms: u64,
    ) -> Result<SidecarStream, SidecarError>;

    async fn shutdown(self: Box<Self>) -> Result<(), SidecarError>;
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    proptest! {
        #[test]
        fn header_round_trips(kind in 1u8..=10, request_id: u32, sequence: u64, len: u64) {
            let kind = FrameKind::from_u8(kind).unwrap();
            let header = FrameHeader { kind, request_id, sequence, payload_len: len % (kind.max_payload() + 1) };
            prop_assert_eq!(FrameHeader::decode(&header.encode()).unwrap(), header);
        }

        #[test]
        fn arbitrary_bytes_never_panic_or_exceed_limits(raw: [u8; FRAME_HEADER_BYTES]) {
            if let Ok(header) = FrameHeader::decode(&raw) {
                prop_assert!(header.payload_len <= header.kind.max_payload());
                prop_assert_eq!(header.encode(), raw);
            }
        }
    }

    #[test]
    fn oversized_payload_is_rejected() {
        let header = FrameHeader {
            kind: FrameKind::Data,
            request_id: 1,
            sequence: 0,
            payload_len: MAX_DATA_BYTES + 1,
        };
        assert!(FrameHeader::decode(&header.encode()).is_err());
    }
}
