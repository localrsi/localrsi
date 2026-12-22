//! LoRA broadcast: chunks, checks, atomic installation and byte accounting (FR-080, NFR-033).
//!
//! The base model is frozen and identical on every node, so the adapter is the whole difference
//! between two policies and is sent in full (`02`, section 8.1).

use std::{
    collections::BTreeSet,
    path::{Component, Path, PathBuf},
    sync::Arc,
};

use localrsi_types::{
    cluster::AdapterBroadcast,
    error::ClusterError,
    id::{ContentHash, NodeId},
    inference::LoraAdapterRef,
    schema,
};
use safetensors::SafeTensors;

use crate::{
    files,
    identity::{file_error, refused},
};

/// 1 MiB.
pub const CHUNK_BYTES: u32 = 1 << 20;
/// Same limit as in `localrsi-inference`.
const FILE_MAX: u64 = 2 * 1024 * 1024 * 1024;
/// `mlx-lm` and `llama.cpp` read the first name, vLLM and SGLang the second.
pub(crate) const FILE_NAMES: [&str; 2] = ["adapters.safetensors", "adapter_model.safetensors"];
/// Length and flag bytes of one gRPC message.
const GRPC_PREFIX: u64 = 5;

/// `LoraAdapterRef::adapter_hash` of a safetensors file. `localrsi-inference` checks the same
/// value before it loads the file.
#[must_use]
pub fn adapter_hash(file: &[u8]) -> ContentHash {
    ContentHash::of_parts("localrsi.adapter.v1", &[file])
}

/// Describes `adapter` for [`localrsi_types::cluster::RolloutPool::publish`].
#[must_use]
pub fn broadcast_of(
    job_id: localrsi_types::id::TrainingJobId,
    adapter: LoraAdapterRef,
    max_staleness: u64,
) -> AdapterBroadcast {
    AdapterBroadcast {
        schema_version: schema::ADAPTER_BROADCAST,
        job_id,
        chunk_bytes: CHUNK_BYTES,
        chunks: chunk_count(adapter.size_bytes, CHUNK_BYTES).unwrap_or(0),
        oldest_accepted: adapter.version.saturating_sub(max_staleness),
        adapter,
    }
}

fn chunk_count(size: u64, chunk_bytes: u32) -> Option<u32> {
    u32::try_from(size.checked_add(u64::from(chunk_bytes) - 1)? / u64::from(chunk_bytes)).ok()
}

/// Shortest round that keeps the broadcast below 2% when peers are served one after the other
/// (TR-44): `50 · peers · size / bandwidth`. `None` while the link speed is unknown.
#[must_use]
pub fn shortest_round_ms(peers: u64, size_bytes: u64, bytes_per_second: u64) -> Option<u64> {
    if bytes_per_second == 0 {
        return None;
    }
    let bytes = 50 * 1_000 * u128::from(peers) * u128::from(size_bytes);
    u64::try_from(bytes.div_ceil(u128::from(bytes_per_second))).ok()
}

/// Checks everything about a broadcast that needs no file.
pub(crate) fn check_broadcast(broadcast: &AdapterBroadcast) -> Result<(), ClusterError> {
    let adapter = &broadcast.adapter;
    schema::check(
        "adapter broadcast",
        broadcast.schema_version,
        schema::ADAPTER_BROADCAST,
    )
    .and_then(|()| schema::check("adapter", adapter.schema_version, schema::ADAPTER_REF))
    .map_err(|error| refused(error.to_string()))?;
    let problem = if adapter.version == 0 {
        "version 0 is the base model"
    } else if adapter.size_bytes == 0 || adapter.size_bytes > FILE_MAX {
        "the adapter size is out of range"
    } else if !(1..=CHUNK_BYTES).contains(&broadcast.chunk_bytes) {
        "the chunk size is out of range"
    } else if chunk_count(adapter.size_bytes, broadcast.chunk_bytes) != Some(broadcast.chunks) {
        "the number of chunks does not match the size"
    } else if broadcast.oldest_accepted > adapter.version {
        "the oldest accepted version is newer than the adapter"
    } else {
        return Ok(());
    };
    Err(refused(problem))
}

/// Size, checksum and header. The header check is that of `localrsi-inference`: LoRA matrices of
/// the stated rank and nothing else, so no file can replace a base weight.
pub(crate) fn check_file(bytes: &[u8], adapter: &LoraAdapterRef) -> Result<(), ClusterError> {
    if bytes.len() as u64 != adapter.size_bytes || adapter_hash(bytes) != adapter.adapter_hash {
        return Err(ClusterError::AdapterCorrupt);
    }
    let (_, metadata) = SafeTensors::read_metadata(bytes)
        .map_err(|_| refused("the adapter is not valid safetensors"))?;
    let tensors = metadata.tensors();
    let rank = adapter.rank as usize;
    let lora = tensors.iter().all(|(name, info)| {
        name.to_ascii_lowercase().contains("lora_")
            && (info.shape.len() != 2 || info.shape.contains(&rank))
    });
    if tensors.is_empty() || !lora {
        return Err(refused(format!(
            "the adapter must hold LoRA tensors of rank {rank} and nothing else"
        )));
    }
    Ok(())
}

/// Reads and checks an adapter below `project_dir`. Blocking.
pub(crate) fn read_file(
    project_dir: &Path,
    adapter: &LoraAdapterRef,
) -> Result<Vec<u8>, ClusterError> {
    let relative = Path::new(&adapter.path);
    let plain = |part: Component<'_>| matches!(part, Component::Normal(_));
    if adapter.path.is_empty() || !relative.components().all(plain) {
        return Err(refused("the adapter path must be relative, without `..`"));
    }
    let failed = |error: std::io::Error| file_error("adapter", &error);
    let root = project_dir.canonicalize().map_err(failed)?;
    let mut file = root.join(relative).canonicalize().map_err(failed)?;
    if file.is_dir() {
        file = FILE_NAMES
            .iter()
            .map(|name| file.join(name))
            .find(|path| path.is_file())
            .ok_or_else(|| refused("the adapter directory has no safetensors file"))?
            .canonicalize()
            .map_err(failed)?;
    }
    if !file.starts_with(&root) {
        return Err(refused("the adapter path leads out of the project"));
    }
    // The size is known before the file is read, so a wrong path cannot fill the memory.
    if file.metadata().map_err(failed)?.len() != adapter.size_bytes {
        return Err(ClusterError::AdapterCorrupt);
    }
    let bytes = std::fs::read(&file).map_err(failed)?;
    check_file(&bytes, adapter)?;
    Ok(bytes)
}

/// Writes checked bytes to `<project_dir>/adapters/<hash>/` and returns the reference that the
/// local backend can load. Blocking. Each file appears complete or not at all.
pub(crate) fn install(
    project_dir: &Path,
    adapter: &LoraAdapterRef,
    bytes: &[u8],
) -> Result<LoraAdapterRef, ClusterError> {
    check_file(bytes, adapter)?;
    let failed = |error: std::io::Error| file_error("adapter", &error);
    let dir = project_dir
        .join("adapters")
        .join(adapter.adapter_hash.to_string());
    files::private_dir(&dir).map_err(failed)?;
    let [first, second] = FILE_NAMES;
    let written = files::write_atomic(&dir, first, bytes).map_err(failed)?;
    // The same file under its second name. A file system without links gets a copy.
    let alias = dir.join(second);
    std::fs::remove_file(&alias).ok();
    if std::fs::hard_link(&written, &alias).is_err() {
        files::write_atomic(&dir, second, bytes).map_err(failed)?;
    }
    Ok(local_reference(adapter))
}

/// The same adapter, at the path where [`install`] puts it.
pub(crate) fn local_reference(adapter: &LoraAdapterRef) -> LoraAdapterRef {
    let path: PathBuf = ["adapters", &adapter.adapter_hash.to_string()]
        .iter()
        .collect();
    LoraAdapterRef {
        path: path.to_string_lossy().into_owned(),
        ..adapter.clone()
    }
}

/// Collects chunks in memory. Nothing reaches the disk before the checksum of the whole file
/// matches.
pub(crate) struct Assembler {
    bytes: Vec<u8>,
    size: u64,
    chunk_bytes: u32,
    chunks: u32,
    next: u32,
}

impl Assembler {
    /// `broadcast` has passed [`check_broadcast`].
    pub fn new(broadcast: &AdapterBroadcast) -> Self {
        Self {
            bytes: Vec::new(),
            size: broadcast.adapter.size_bytes,
            chunk_bytes: broadcast.chunk_bytes,
            chunks: broadcast.chunks,
            next: 0,
        }
    }

    /// First chunk that is still missing. A broken transfer resumes here.
    pub fn next_chunk(&self) -> u32 {
        self.next
    }

    pub fn is_complete(&self) -> bool {
        self.next == self.chunks
    }

    pub fn push(&mut self, index: u32, data: &[u8]) -> Result<(), ClusterError> {
        let start = u64::from(index) * u64::from(self.chunk_bytes);
        let expected = self
            .size
            .saturating_sub(start)
            .min(u64::from(self.chunk_bytes));
        if self.is_complete() || index != self.next || data.len() as u64 != expected {
            return Err(ClusterError::AdapterCorrupt);
        }
        self.bytes.extend_from_slice(data);
        self.next += 1;
        Ok(())
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// One published version and what it cost to distribute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BroadcastReport {
    pub version: u64,
    pub size_bytes: u64,
    /// Adapter bytes sent to all peers, repeated chunks included.
    pub payload_bytes: u64,
    /// The same with protobuf and gRPC framing. TLS and TCP headers are not visible here.
    pub wire_bytes: u64,
    /// Nodes that were connected at the start and have reported the version since.
    pub confirmed: u32,
    /// First byte sent to last confirmation so far. `None` before the first confirmation.
    pub elapsed_ms: Option<u64>,
}

impl BroadcastReport {
    /// NFR-033: share of a round that the broadcast took. Below 0.02 passes.
    #[must_use]
    pub fn overhead(&self, round_ms: u64) -> Option<f64> {
        let elapsed = self.elapsed_ms?;
        (round_ms > 0).then(|| elapsed as f64 / round_ms as f64)
    }

    /// Bytes on the wire beyond the adapter itself, as a share of the adapter.
    #[must_use]
    pub fn framing_overhead(&self) -> Option<f64> {
        let extra = self.wire_bytes.checked_sub(self.payload_bytes)?;
        (self.payload_bytes > 0).then(|| extra as f64 / self.payload_bytes as f64)
    }
}

/// A version that workers may fetch.
pub(crate) struct Published {
    pub broadcast: AdapterBroadcast,
    pub bytes: Arc<Vec<u8>>,
    pub report: BroadcastReport,
    pub first_byte: Option<tokio::time::Instant>,
    /// Nodes that were connected when it was published and have not confirmed it. A node that
    /// joins later does not lengthen the broadcast.
    waiting: BTreeSet<NodeId>,
}

impl Published {
    pub fn new(broadcast: AdapterBroadcast, bytes: Vec<u8>, peers: BTreeSet<NodeId>) -> Self {
        Self {
            waiting: peers,
            report: BroadcastReport {
                version: broadcast.adapter.version,
                size_bytes: broadcast.adapter.size_bytes,
                payload_bytes: 0,
                wire_bytes: 0,
                confirmed: 0,
                elapsed_ms: None,
            },
            broadcast,
            bytes: Arc::new(bytes),
            first_byte: None,
        }
    }

    pub fn count_chunk(&mut self, payload: usize, message: usize) {
        self.first_byte
            .get_or_insert_with(tokio::time::Instant::now);
        self.report.payload_bytes += payload as u64;
        self.report.wire_bytes += message as u64 + GRPC_PREFIX;
    }

    pub fn confirm(&mut self, node: NodeId) {
        if !self.waiting.remove(&node) {
            return;
        }
        self.report.confirmed += 1;
        self.report.elapsed_ms = self
            .first_byte
            .map(|start| u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX));
    }
}

/// Synthetic adapters for tests.
#[cfg(test)]
pub(crate) mod fixture {
    use super::*;

    pub(crate) fn file(rank: usize, columns: usize, fill: u8) -> Vec<u8> {
        let data = vec![fill; rank * columns * 2];
        let view = |shape| {
            safetensors::tensor::TensorView::new(safetensors::Dtype::F16, shape, &data).unwrap()
        };
        let tensors = [
            ("layers.0.q_proj.lora_a", view(vec![columns, rank])),
            ("layers.0.q_proj.lora_b", view(vec![rank, columns])),
        ];
        safetensors::serialize(tensors, None).unwrap()
    }

    pub(crate) fn reference(bytes: &[u8], version: u64, rank: u32) -> LoraAdapterRef {
        LoraAdapterRef {
            schema_version: 1,
            adapter_hash: adapter_hash(bytes),
            version,
            base_model: "m".to_owned(),
            base_weights_hash: ContentHash([7; 32]),
            rank,
            target_modules: vec!["q_proj".to_owned()],
            size_bytes: bytes.len() as u64,
            path: format!("published/v{version}.safetensors"),
        }
    }
}

#[cfg(test)]
mod tests {
    use localrsi_types::id::TrainingJobId;

    use super::*;

    const JOB: TrainingJobId = TrainingJobId([1; 16]);

    /// The contract with `localrsi-inference`: `of_parts` with exactly one part, length prefixes
    /// included.
    #[test]
    fn the_checksum_is_the_one_that_inference_checks() {
        let bytes = fixture::file(4, 8, 1);
        let mut hasher = blake3::Hasher::new();
        for part in [b"localrsi.adapter.v1".as_slice(), &bytes] {
            hasher.update(&(part.len() as u64).to_le_bytes());
            hasher.update(part);
        }
        assert_eq!(adapter_hash(&bytes).0, *hasher.finalize().as_bytes());
        assert_ne!(adapter_hash(&bytes).0, *blake3::hash(&bytes).as_bytes());
    }

    #[test]
    fn chunks_arrive_in_order_with_exact_sizes() {
        let bytes = fixture::file(16, 512, 3);
        let mut broadcast = broadcast_of(JOB, fixture::reference(&bytes, 1, 16), 2);
        broadcast.chunk_bytes = 10_000;
        broadcast.chunks = u32::try_from(bytes.len().div_ceil(10_000)).unwrap();
        check_broadcast(&broadcast).unwrap();
        assert!(broadcast.chunks > 3);

        let chunks: Vec<&[u8]> = bytes.chunks(10_000).collect();
        let mut assembler = Assembler::new(&broadcast);
        assembler.push(0, chunks[0]).unwrap();
        for (index, data) in [
            (0, chunks[0]),
            (2, chunks[2]),
            (1, &chunks[1][1..]),
            (1, &bytes[..10_001]),
            (1, &[]),
        ] {
            assert!(assembler.push(index, data).is_err(), "{index}");
        }
        assert_eq!(assembler.next_chunk(), 1);
        for (index, data) in chunks.iter().enumerate().skip(1) {
            assembler.push(u32::try_from(index).unwrap(), data).unwrap();
        }
        assert!(assembler.is_complete());
        assert!(assembler.push(broadcast.chunks, &[]).is_err());
        assert_eq!(assembler.into_bytes(), bytes);
    }

    #[test]
    fn one_flipped_bit_leaves_no_file() {
        let project = tempfile::tempdir().unwrap();
        let mut bytes = fixture::file(4, 8, 1);
        let adapter = fixture::reference(&bytes, 1, 4);
        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        assert!(matches!(
            install(project.path(), &adapter, &bytes),
            Err(ClusterError::AdapterCorrupt)
        ));
        assert_eq!(std::fs::read_dir(project.path()).unwrap().count(), 0);

        bytes[last] ^= 1;
        let local = install(project.path(), &adapter, &bytes).unwrap();
        // Again, as after a restart.
        assert_eq!(install(project.path(), &adapter, &bytes).unwrap(), local);
        let dir = project.path().join(&local.path);
        for name in FILE_NAMES {
            assert_eq!(std::fs::read(dir.join(name)).unwrap(), bytes);
        }
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        assert_eq!(read_file(project.path(), &local).unwrap(), bytes);
    }

    #[test]
    fn a_file_that_is_not_lora_is_refused_even_with_a_good_checksum() {
        let bytes = fixture::file(4, 8, 1);
        let wrong_rank = fixture::reference(&bytes, 1, 5);
        assert!(check_file(&bytes, &wrong_rank).is_err());
        let garbage = b"not safetensors".to_vec();
        assert!(check_file(&garbage, &fixture::reference(&garbage, 1, 4)).is_err());
        let data = [0; 32];
        let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F16, vec![4, 4], &data)
            .unwrap();
        let base = safetensors::serialize([("model.embed.weight", view)], None).unwrap();
        assert!(check_file(&base, &fixture::reference(&base, 1, 4)).is_err());
    }

    #[test]
    fn adapter_paths_stay_inside_the_project() {
        let outer = tempfile::tempdir().unwrap();
        let project = outer.path().join("project");
        std::fs::create_dir(&project).unwrap();
        let bytes = fixture::file(4, 8, 1);
        std::fs::write(outer.path().join("x"), &bytes).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(outer.path().join("x"), project.join("link")).unwrap();
        for path in ["../x", "", "/etc/hosts", "link", "missing"] {
            let mut adapter = fixture::reference(&bytes, 1, 4);
            adapter.path = path.to_owned();
            assert!(read_file(&project, &adapter).is_err(), "{path}");
        }
    }

    #[test]
    fn broadcasts_that_contradict_themselves_are_refused() {
        let bytes = fixture::file(4, 8, 1);
        let good = broadcast_of(JOB, fixture::reference(&bytes, 3, 4), 2);
        check_broadcast(&good).unwrap();
        assert_eq!((good.chunks, good.oldest_accepted), (1, 1));
        let check = |change: &dyn Fn(&mut AdapterBroadcast)| {
            let mut bad = good.clone();
            change(&mut bad);
            assert!(check_broadcast(&bad).is_err());
        };
        check(&|bad| bad.chunks = 2);
        check(&|bad| bad.chunk_bytes = 0);
        check(&|bad| bad.chunk_bytes = CHUNK_BYTES + 1);
        check(&|bad| bad.oldest_accepted = 4);
        check(&|bad| bad.schema_version = 9);
        check(&|bad| bad.adapter.version = 0);
        check(&|bad| bad.adapter.size_bytes = u64::MAX);
    }

    /// `02` section 8.1 and `06` section 6.1: 30.67 MB to 3 peers needs 39.2 s at 117.5 MB/s.
    #[test]
    fn nfr_033_round_length_matches_the_specification() {
        let round = |peers, bandwidth| shortest_round_ms(peers, 30_670_848, bandwidth).unwrap();
        assert_eq!(round(3, 117_500_000), 39_155);
        assert_eq!(round(3, 1_175_000_000), 3_916);
        assert_eq!(shortest_round_ms(3, 1, 0), None);
        let report = BroadcastReport {
            version: 1,
            size_bytes: 30_670_848,
            payload_bytes: 3 * 30_670_848,
            wire_bytes: 3 * 30_670_848 + 1_000,
            confirmed: 3,
            // 3 transfers of 261 ms.
            elapsed_ms: Some(783),
        };
        assert!(report.overhead(39_155).unwrap() < 0.02);
        assert!(report.overhead(39_000).unwrap() > 0.02);
        assert_eq!(report.overhead(0), None);
    }
}
