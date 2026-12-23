//! Documents, the split and the locks of `pretrain-research`, in the version-2 shapes of
//! `workers/pretrain-runner/README.md` (`11c`, sections 1 and 2).
//!
//! The order is fixed: load, join documents into clusters and drop duplicate content, fingerprint
//! the corpus, derive the split seed from that fingerprint, split whole clusters, lock. The
//! training seed appears nowhere in it, so a new training seed can never move a document into or
//! out of the Sealed Vault.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    ffi::OsString,
    fs::{self, DirBuilder, OpenOptions, Permissions},
    io::{self, Read, Write},
    os::unix::fs::{DirBuilderExt, DirEntryExt, MetadataExt, OpenOptionsExt, PermissionsExt},
    path::{Component, Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{app::hex, cli::Exit, exit::refuse};

pub(super) const FIT: &str = "fit";
pub(super) const INNER: &str = "inner_holdout";
pub(super) const SEALED: &str = "sealed_vault";
pub(super) const LOCK_VERSION: u32 = 2;
const VAULT_PERCENT: u64 = 40;
/// Inner holdout fold 0 is buckets `[0, 15)` of Discovery's `[0, 60)`.
const INNER_BUCKETS: u64 = 15;

/// One document must fit a `Data` frame with its record header (`corpus.py`).
pub(super) const MAX_FILE_BYTES: u64 = 8 * 1024 * 1024 - 4096;
pub(super) const MAX_TOTAL_BYTES: u64 = 1 << 30;
pub(super) const MAX_DOCUMENTS: usize = 200_000;
const MAX_DEPTH: usize = 64;
pub(super) const MAX_ID_BYTES: usize = 4096;
pub(super) const MAX_DOMAIN_BYTES: usize = 64;
/// A source group name, UTF-8 (`eval_gate.MAX_GROUP_BYTES`).
pub(super) const MAX_GROUP_BYTES: usize = 256;
const MAX_RECORD_BYTES: u64 = 64 * 1024;
/// Every name of every directory listed counts against this, so a tree of many small directories
/// cannot be listed without bound (`corpus.MAX_DIRECTORY_ENTRIES`, `11e` 11c corpus confinement).
const MAX_DIRECTORY_ENTRIES: usize = 2 * MAX_DOCUMENTS;
/// Links followed on the way to the corpus root, all owned by root (`corpus.MAX_ROOT_LINKS`).
const MAX_ROOT_LINKS: usize = 16;

/// Open flags, spelled out because this crate links no `libc` and the workspace's `rustix` has no
/// `fs` feature (`Cargo.toml` is frozen for this change). `std` adds `O_CLOEXEC` itself. Checked
/// against the macOS SDK's `sys/fcntl.h` and `libc` 0.2.192 (P5-C2a-fix3 #13).
mod flags {
    #[cfg(target_os = "macos")]
    mod os {
        pub const NOFOLLOW: i32 = 0x0100;
        pub const NONBLOCK: i32 = 0x0004;
        pub const DIRECTORY: i32 = 0x0010_0000;
        /// `O_NOFOLLOW_ANY`, macOS 11 and later: no link anywhere in the path is followed, the
        /// last component included. The kernel refuses it together with `O_NOFOLLOW` (`EINVAL`).
        pub const NO_LINKS: i32 = 0x2000_0000;
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    mod os {
        pub const NOFOLLOW: i32 = 0o400_000;
        pub const NONBLOCK: i32 = 0o4_000;
        pub const DIRECTORY: i32 = 0o200_000;
        /// The last component; the others are resolved from a held descriptor (`Dir::child`).
        pub const NO_LINKS: i32 = NOFOLLOW;
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    mod os {
        pub const NOFOLLOW: i32 = 0o100_000;
        pub const NONBLOCK: i32 = 0o4_000;
        pub const DIRECTORY: i32 = 0o40_000;
        pub const NO_LINKS: i32 = NOFOLLOW;
    }
    #[cfg(any(target_os = "freebsd", target_os = "openbsd", target_os = "netbsd"))]
    mod os {
        pub const NOFOLLOW: i32 = 0x0100;
        pub const NONBLOCK: i32 = 0x0004;
        #[cfg(not(target_os = "netbsd"))]
        pub const DIRECTORY: i32 = 0x0002_0000;
        #[cfg(target_os = "netbsd")]
        pub const DIRECTORY: i32 = 0x0020_0000;
        /// The last component; the others come from a path of checked components (`open_root`).
        pub const NO_LINKS: i32 = NOFOLLOW;
    }
    #[cfg(not(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )
    )))]
    mod os {
        pub const NOFOLLOW: i32 = 0;
        pub const NONBLOCK: i32 = 0;
        pub const DIRECTORY: i32 = 0;
        pub const NO_LINKS: i32 = 0;
    }
    pub(super) use os::*;
}

/// `O_NOFOLLOW | O_NONBLOCK`. The `(dev, ino)` comparison after the open is what guarantees that
/// the file read is the regular file that was checked; the flags make the common case fail early.
const OPEN_FLAGS: i32 = flags::NOFOLLOW | flags::NONBLOCK;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Doc {
    pub(super) id: String,
    pub(super) domain: String,
    /// Source group (`eval_gate.Document.group`): documents of one group are one cluster of the
    /// Sealed test, and the group is bound into the lock and carried on the wire (`11d`, High).
    /// The directory loader and the synthetic corpus assign none, so every document is its own
    /// source unless its content repeats another's.
    pub(super) group: Option<String>,
    pub(super) data: Vec<u8>,
}

impl Doc {
    pub(super) fn digest(&self) -> [u8; 32] {
        hash_parts("localrsi.pretrain.doc.v1", &[&self.data])
    }
}

/// SHA-256 over a domain and length-prefixed parts, as `_util.hash_parts` of the worker.
pub(super) fn hash_parts(domain: &str, parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for part in std::iter::once(domain.as_bytes()).chain(parts.iter().copied()) {
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    hasher.finalize().into()
}

fn first_u64(hash: &[u8; 32]) -> u64 {
    let mut first = [0u8; 8];
    first.copy_from_slice(&hash[..8]);
    u64::from_le_bytes(first)
}

/// `eval_gate.group_part`: `0x00` for no group, `0x01` and the name otherwise.
fn group_part(group: Option<&str>) -> Vec<u8> {
    match group {
        None => vec![0],
        Some(name) => {
            let mut part = Vec::with_capacity(1 + name.len());
            part.push(1);
            part.extend_from_slice(name.as_bytes());
            part
        }
    }
}

/// `eval_gate.check_group`: no group, or a name of 1 to `MAX_GROUP_BYTES` bytes. An empty name is
/// refused, so "no group" has one spelling in the lock and on the wire.
fn check_group(doc: &Doc) -> anyhow::Result<()> {
    match doc.group.as_deref() {
        Some(name) if name.is_empty() || name.len() > MAX_GROUP_BYTES => Err(refuse(
            Exit::Usage,
            format!(
                "the source group of `{}` must be 1 to {MAX_GROUP_BYTES} bytes",
                doc.id
            ),
        )),
        _ => Ok(()),
    }
}

/// `(id, domain, digest)` per document, or `(id, domain, group_part, digest)` under the `.groups`
/// variant of `domain` when any document has a group. A corpus without groups keeps the hash it
/// always had, so pinned splits and the Vault ledger stay valid (`eval_gate.lock`).
fn identity_hash(domain: &str, head: &[&[u8]], ordered: &[&Doc]) -> [u8; 32] {
    let grouped = ordered.iter().any(|doc| doc.group.is_some());
    let digests: Vec<[u8; 32]> = ordered.iter().map(|doc| doc.digest()).collect();
    let groups: Vec<Vec<u8>> = if grouped {
        ordered
            .iter()
            .map(|doc| group_part(doc.group.as_deref()))
            .collect()
    } else {
        Vec::new()
    };
    let mut counts = Vec::with_capacity(16);
    counts.extend_from_slice(&(ordered.len() as u64).to_le_bytes());
    counts.extend_from_slice(&total_bytes(ordered).to_le_bytes());
    let mut parts: Vec<&[u8]> = Vec::with_capacity(4 * ordered.len() + head.len() + 1);
    parts.extend_from_slice(head);
    for (index, (doc, digest)) in ordered.iter().zip(&digests).enumerate() {
        parts.extend([doc.id.as_bytes(), doc.domain.as_bytes()]);
        if let Some(group) = groups.get(index) {
            parts.push(group);
        }
        parts.push(digest);
    }
    parts.push(&counts);
    if grouped {
        hash_parts(&format!("{domain}.groups"), &parts)
    } else {
        hash_parts(domain, &parts)
    }
}

// ---------------------------------------------------------------- independent clusters

/// `eval_gate.cluster_index`: document ID to the key of its connected component in the graph whose
/// edges join identical content OR one source group (`11d`, High). Twelve copies of one text under
/// twelve groups are one cluster, and so are twelve texts of one group. The key is `c:` and the
/// smallest content digest of the component.
pub(super) fn cluster_index(docs: &[Doc]) -> BTreeMap<&str, String> {
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut parent: Vec<usize> = (0..docs.len()).collect();
    let digests: Vec<[u8; 32]> = docs.iter().map(Doc::digest).collect();
    let mut by_content: BTreeMap<[u8; 32], usize> = BTreeMap::new();
    let mut by_group: BTreeMap<&str, usize> = BTreeMap::new();
    for (index, doc) in docs.iter().enumerate() {
        let mut join = |other: usize| {
            let (a, b) = (find(&mut parent, other), find(&mut parent, index));
            if a != b {
                parent[a.max(b)] = a.min(b);
            }
        };
        join(*by_content.entry(digests[index]).or_insert(index));
        if let Some(group) = doc.group.as_deref() {
            join(*by_group.entry(group).or_insert(index));
        }
    }
    let mut smallest: BTreeMap<usize, [u8; 32]> = BTreeMap::new();
    for (index, digest) in digests.iter().enumerate() {
        let root = find(&mut parent, index);
        let held = smallest.entry(root).or_insert(*digest);
        if *digest < *held {
            *held = *digest;
        }
    }
    let mut out = BTreeMap::new();
    for (index, doc) in docs.iter().enumerate() {
        let root = find(&mut parent, index);
        let key = smallest.get(&root).copied().unwrap_or(digests[index]);
        out.insert(doc.id.as_str(), format!("c:{}", hex(&key)));
    }
    out
}

/// `eval_gate.source_clusters`: independent clusters with at least one byte, the number the Sealed
/// receipt must report as `source_clusters`.
pub(super) fn source_clusters(docs: &[Doc]) -> u64 {
    let keys = cluster_index(docs);
    let with_bytes: BTreeSet<&String> = docs
        .iter()
        .filter(|doc| !doc.data.is_empty())
        .filter_map(|doc| keys.get(doc.id.as_str()))
        .collect();
    with_bytes.len() as u64
}

// ---------------------------------------------------------------- dedupe, fingerprint, split

/// Identical content counts once: the smallest ID of every digest is kept (`eval_gate.dedupe`).
/// Runs before the split, so two copies of one text can never land on both sides of the Vault.
/// Returns the kept documents sorted by ID and the number dropped. A repeated ID is refused.
///
/// The clusters are found on every document BEFORE any is dropped (P5-C2a-fix3 #12): a dropped
/// copy can be the only link between two sources. Every kept document of a cluster with a source
/// group then carries the cluster key as its group, so the locks, the fingerprint and the wire
/// bind the whole cluster and [`cluster_index`] of any partition finds it again. A cluster without
/// a group gets none, so a corpus without groups keeps its locks and its split.
pub(super) fn dedupe(docs: Vec<Doc>) -> anyhow::Result<(Vec<Doc>, usize)> {
    let total = docs.len();
    let mut ids = BTreeSet::new();
    for doc in &docs {
        check_group(doc)?;
        if !ids.insert(doc.id.as_str()) {
            return Err(refuse(
                Exit::Usage,
                format!("duplicate document `{}`", doc.id),
            ));
        }
    }
    let keys: BTreeMap<String, String> = cluster_index(&docs)
        .into_iter()
        .map(|(id, key)| (id.to_owned(), key))
        .collect();
    let grouped: BTreeSet<&String> = docs
        .iter()
        .filter(|doc| doc.group.is_some())
        .filter_map(|doc| keys.get(&doc.id))
        .collect();
    let mut best: BTreeMap<[u8; 32], Doc> = BTreeMap::new();
    for mut doc in docs {
        let digest = doc.digest();
        let keep = best.get(&digest).is_none_or(|held| doc.id < held.id);
        if keep {
            if let Some(key) = keys.get(&doc.id).filter(|key| grouped.contains(key)) {
                doc.group = Some(key.clone());
            }
            best.insert(digest, doc);
        }
    }
    let mut kept: Vec<Doc> = best.into_values().collect();
    kept.sort_by(|a, b| a.id.cmp(&b.id));
    let dropped = total - kept.len();
    Ok((kept, dropped))
}

/// Identity of the deduplicated corpus before any split: every `(id, domain, digest)` sorted by
/// ID, then the counts. Neither seed enters it (`11c`: the old identity hashed the partitions).
/// Source groups enter it as they enter a lock, so a new grouping is a new corpus.
pub(super) fn fingerprint(docs: &[Doc]) -> [u8; 32] {
    let mut ordered: Vec<&Doc> = docs.iter().collect();
    ordered.sort_by(|a, b| a.id.cmp(&b.id));
    identity_hash("localrsi.pretrain.dataset.v2", &[], &ordered)
}

fn total_bytes(docs: &[&Doc]) -> u64 {
    docs.iter().map(|doc| doc.data.len() as u64).sum()
}

/// The split seed is a function of the corpus alone. It is persisted with the split
/// ([`pin_split`]) and never read from the training seed.
pub(super) fn split_seed(fingerprint: &[u8; 32]) -> u64 {
    first_u64(&hash_parts(
        "localrsi.pretrain.split_seed.v1",
        &[fingerprint],
    ))
}

/// `eval_gate.bucket`.
pub(super) fn bucket(id: &str, seed: u64) -> u64 {
    let hash = hash_parts(
        "localrsi.pretrain.split.v1",
        &[&seed.to_le_bytes(), id.as_bytes()],
    );
    first_u64(&hash) % 100
}

pub(super) struct Split {
    pub(super) fit: Vec<Doc>,
    pub(super) inner: Vec<Doc>,
    pub(super) sealed: Vec<Doc>,
}

/// `[0, 60)` Discovery, `[60, 100)` Sealed; inner fold 0 is `[0, 15)` (`eval_gate.partition_of`).
/// `docs` must already be deduplicated ([`dedupe`]).
///
/// Whole clusters (`eval_gate.split`, P5-C2a-fix3 #12): every document goes where the smallest ID
/// of its cluster goes, so one cluster never straddles the Vault. A document alone in its cluster
/// is placed by its own ID, as before.
pub(super) fn split(docs: Vec<Doc>, split_seed: u64) -> anyhow::Result<Split> {
    let buckets: Vec<u64> = {
        let keys = cluster_index(&docs);
        let mut anchor: BTreeMap<&str, &str> = BTreeMap::new();
        for doc in &docs {
            let key = keys
                .get(doc.id.as_str())
                .map_or(doc.id.as_str(), String::as_str);
            let held = anchor.entry(key).or_insert(doc.id.as_str());
            if doc.id.as_str() < *held {
                *held = doc.id.as_str();
            }
        }
        docs.iter()
            .map(|doc| {
                let key = keys
                    .get(doc.id.as_str())
                    .map_or(doc.id.as_str(), String::as_str);
                bucket(anchor.get(key).copied().unwrap_or(&doc.id), split_seed)
            })
            .collect()
    };
    let mut out = Split {
        fit: Vec::new(),
        inner: Vec::new(),
        sealed: Vec::new(),
    };
    for (doc, place) in docs.into_iter().zip(buckets) {
        match place {
            b if b >= 100 - VAULT_PERCENT => out.sealed.push(doc),
            b if b < INNER_BUCKETS => out.inner.push(doc),
            _ => out.fit.push(doc),
        }
    }
    for part in [&mut out.fit, &mut out.inner, &mut out.sealed] {
        part.sort_by(|a, b| a.id.cmp(&b.id));
    }
    let empty = |part: &[Doc]| part.iter().all(|doc| doc.data.is_empty());
    if empty(&out.fit) || empty(&out.inner) || empty(&out.sealed) {
        return Err(refuse(
            Exit::AuditBlocked,
            "the corpus is too small for a Fit, inner holdout and Sealed partition",
        ));
    }
    Ok(out)
}

/// A version-2 partition lock, exactly the five keys of `eval_gate.CorpusLock`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CorpusLock {
    pub(super) version: u32,
    pub(super) partition: String,
    pub(super) documents: u64,
    pub(super) bytes: u64,
    pub(super) hash: String,
}

/// `eval_gate.lock`: SHA-256 over the partition name, `(doc_id, domain, digest)` sorted by ID,
/// then the counts. The domain is bound because it steers the curriculum sampler. With any source
/// group the hash runs under `localrsi.pretrain.lock.v2.groups` and binds `group_part` per
/// document, so a group can change the clusters of the Sealed test only together with the lock and
/// therefore the freeze (`11d`, High).
pub(super) fn lock(partition: &str, docs: &[Doc]) -> CorpusLock {
    let mut ordered: Vec<&Doc> = docs.iter().collect();
    ordered.sort_by(|a, b| a.id.cmp(&b.id));
    let hash = identity_hash(
        "localrsi.pretrain.lock.v2",
        &[partition.as_bytes()],
        &ordered,
    );
    CorpusLock {
        version: LOCK_VERSION,
        partition: partition.to_owned(),
        documents: ordered.len() as u64,
        bytes: total_bytes(&ordered),
        hash: hex(&hash),
    }
}

// ---------------------------------------------------------------- the pinned split

/// What a corpus's split was the first time it was seen. A later run on the same corpus must
/// arrive at the same record, or it is refused: the Vault membership of a corpus never changes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SplitRecord {
    pub(super) schema_version: u32,
    pub(super) dataset_fingerprint: String,
    pub(super) split_seed: u64,
    pub(super) fit: String,
    pub(super) inner_holdout: String,
    pub(super) sealed_vault: String,
}

/// Stores `record` under `dir`, or checks it against the stored one. `true` when it is new.
pub(super) fn pin_split(dir: &Path, record: &SplitRecord) -> anyhow::Result<bool> {
    private_dir(dir)?;
    let path = dir.join(format!("{}.json", record.dataset_fingerprint));
    match fs::symlink_metadata(&path) {
        Ok(meta) => {
            if !meta.is_file() || meta.len() > MAX_RECORD_BYTES {
                return Err(refuse(
                    Exit::Policy,
                    "the pinned split of this corpus is not a regular file",
                ));
            }
            let bytes = read_bounded(&path, &meta)?;
            let stored: SplitRecord = serde_json::from_slice(&bytes).map_err(|_| {
                refuse(
                    Exit::Policy,
                    "the pinned split of this corpus is unreadable",
                )
            })?;
            if &stored != record {
                return Err(refuse(
                    Exit::Policy,
                    "the Sealed Vault membership of this corpus differs from its pinned split",
                ));
            }
            Ok(false)
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            write_private(&path, &serde_json::to_vec_pretty(record)?)?;
            Ok(true)
        }
        Err(error) => Err(error.into()),
    }
}

/// Creates `path` and missing parents as `0700`, and gives an existing one that mode.
pub(super) fn private_dir(path: &Path) -> io::Result<()> {
    DirBuilder::new().recursive(true).mode(0o700).create(path)?;
    fs::set_permissions(path, Permissions::from_mode(0o700))
}

/// `0600`, through a temporary file, `fsync` and a rename.
pub(super) fn write_private(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    let temporary = path.with_extension("tmp");
    match fs::remove_file(&temporary) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error.into()),
        _ => {}
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temporary)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    fs::rename(&temporary, path)?;
    Ok(())
}

// ---------------------------------------------------------------- the directory loader

fn changed() -> anyhow::Error {
    refuse(Exit::Policy, "the corpus changed while it was read")
}

fn unreadable(_: io::Error) -> anyhow::Error {
    refuse(Exit::Usage, "the corpus directory cannot be read")
}

fn linked() -> anyhow::Error {
    refuse(
        Exit::Policy,
        "the corpus is reached through, or contains, a symbolic link",
    )
}

fn over_budget() -> anyhow::Error {
    refuse(
        Exit::Preflight,
        "the corpus exceeds the document or byte budget",
    )
}

struct Budget {
    documents: usize,
    bytes: u64,
    entries: usize,
    max_entries: usize,
}

fn identity(meta: &fs::Metadata) -> (u64, u64) {
    (meta.dev(), meta.ino())
}

/// Names are looked up by path, not through the held descriptor ([`Dir`]): everywhere but Linux.
const BY_PATH: bool = !cfg!(target_os = "linux");

/// On a path lookup, the `lstat` of a listed name must be the inode that the listing of the held
/// directory reported for it, so a directory replaced after the listing is refused (P5-C2a-fix3
/// #13). A mount point below the corpus root fails this too, and is refused.
fn listed(seen: &fs::Metadata, ino: u64) -> anyhow::Result<()> {
    if BY_PATH && seen.ino() != ino {
        return Err(changed());
    }
    Ok(())
}

/// An open directory of the corpus walk, with the link-free absolute path it was opened at.
///
/// Names below it are looked up relative to the descriptor where safe Rust can do that, so a path
/// an attacker redirects while the walk runs is never followed (`11e`, 11c corpus confinement).
/// `std` has no stable `openat` (`std::fs::Dir` is unstable), this crate links no `libc`, and the
/// workspace's `rustix` has no `fs` feature, so this uses what the kernel offers:
///
/// - Linux: `/proc/self/fd/<fd>/<name>`. The kernel resolves the descriptor itself, so the lookup
///   happens in the directory we hold whatever is renamed or replaced by a link meanwhile.
/// - macOS: `/dev/fd/<fd>` only duplicates the descriptor. A name below it does not exist and it
///   cannot be listed (`fix3_13_dev_fd_resolves_children_only_on_linux`, P5-C2a-fix3 #13), so a
///   name is looked up by its path ([`BY_PATH`]) and opened with `O_NOFOLLOW_ANY`, which refuses a
///   link in ANY component: a directory swapped for a link fails instead of being followed. The
///   path was built from components each checked not to be a link (`open_root`). What a path
///   lookup alone cannot exclude, a directory renamed and replaced by another real directory, is
///   bound by identity: the parent path must name the held descriptor before and after every
///   listing and every open, the `lstat` of a listed name must be the inode the listing reported,
///   and the opened descriptor must be the `(dev, ino)` of that `lstat` ([`listed`]). A
///   replacement swapped in and back between two of these checks is the one race left; it can
///   reach only a real directory, never a link.
/// - Other unix systems: the same, with `O_NOFOLLOW` on the last component only.
struct Dir {
    file: fs::File,
    path: PathBuf,
    identity: (u64, u64),
}

impl Dir {
    fn root() -> anyhow::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(flags::DIRECTORY)
            .open("/")
            .map_err(unreadable)?;
        let identity = identity(&file.metadata().map_err(unreadable)?);
        Ok(Self {
            file,
            path: PathBuf::from("/"),
            identity,
        })
    }

    /// Where `name` inside this directory is examined or opened.
    fn child(&self, name: &std::ffi::OsStr) -> PathBuf {
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            PathBuf::from(format!("/proc/self/fd/{}", self.file.as_raw_fd())).join(name)
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.path.join(name)
        }
    }

    /// What `read_dir` opens to list this directory.
    fn listing(&self) -> PathBuf {
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            PathBuf::from(format!("/proc/self/fd/{}", self.file.as_raw_fd()))
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.path.clone()
        }
    }

    /// `lstat` of `name`, relative to this directory.
    fn examine(&self, name: &std::ffi::OsStr) -> anyhow::Result<fs::Metadata> {
        fs::symlink_metadata(self.child(name)).map_err(unreadable)
    }

    /// Opens `name` without following a link, then confirms it is what `seen` described. A path
    /// lookup also needs the parent path to name this directory before and after the open.
    fn open(&self, name: &std::ffi::OsStr, seen: &fs::Metadata) -> anyhow::Result<fs::File> {
        if BY_PATH {
            self.unmoved()?;
        }
        let mut custom = flags::NO_LINKS | flags::NONBLOCK;
        if seen.is_dir() {
            custom |= flags::DIRECTORY;
        }
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(custom)
            .open(self.child(name))
            .map_err(|_| linked())?;
        let opened = file.metadata().map_err(unreadable)?;
        if identity(&opened) != identity(seen) || opened.is_dir() != seen.is_dir() {
            return Err(changed());
        }
        if BY_PATH {
            self.unmoved()?;
        }
        Ok(file)
    }

    fn enter(&self, name: &std::ffi::OsStr, seen: &fs::Metadata) -> anyhow::Result<Self> {
        let file = self.open(name, seen)?;
        Ok(Self {
            file,
            path: self.path.join(name),
            identity: identity(seen),
        })
    }

    /// The pathname still names the directory we hold.
    fn unmoved(&self) -> anyhow::Result<()> {
        match fs::symlink_metadata(&self.path) {
            Ok(meta) if !meta.file_type().is_symlink() && identity(&meta) == self.identity => {
                Ok(())
            }
            _ => Err(changed()),
        }
    }

    /// Sorted names with the inode the listing reported for each ([`listed`]), every one charged
    /// to the cumulative entry budget before it is kept.
    fn list(&self, budget: &mut Budget) -> anyhow::Result<Vec<(String, u64)>> {
        if BY_PATH {
            self.unmoved()?;
        }
        let mut names = Vec::new();
        for entry in fs::read_dir(self.listing()).map_err(unreadable)? {
            budget.entries += 1;
            if budget.entries > budget.max_entries {
                return Err(over_budget());
            }
            let entry = entry.map_err(unreadable)?;
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| refuse(Exit::Usage, "a corpus file name is not valid UTF-8"))?;
            names.push((name, entry.ino()));
        }
        self.unmoved()?;
        names.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(names)
    }
}

/// The normal components of `path`, made absolute against the working directory and with `.` and
/// `..` resolved by name, as `os.path.abspath` does in `corpus.py`.
fn components(path: &Path) -> anyhow::Result<VecDeque<OsString>> {
    let absolute = std::path::absolute(path).map_err(unreadable)?;
    let mut out: VecDeque<OsString> = VecDeque::new();
    for part in absolute.components() {
        match part {
            Component::Normal(name) => out.push_back(name.to_owned()),
            Component::ParentDir => {
                out.pop_back();
            }
            Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
        }
    }
    Ok(out)
}

/// Opens the corpus root one component at a time from `/`, each relative to the directory before
/// it (`corpus._open_root`). A link is followed only when root owns both it and the directory that
/// holds it (`/var` or `/tmp` on macOS), and never as the last component: a user's link anywhere on
/// the way is refused, as is a link target with `..`.
fn open_root(path: &Path) -> anyhow::Result<Dir> {
    let mut pending = components(path)?;
    let mut dir = Dir::root()?;
    let mut links = 0usize;
    while let Some(name) = pending.pop_front() {
        let seen = dir.examine(&name)?;
        if seen.file_type().is_symlink() {
            let holder = dir.file.metadata().map_err(unreadable)?;
            links += 1;
            if pending.is_empty() || seen.uid() != 0 || holder.uid() != 0 || links > MAX_ROOT_LINKS
            {
                return Err(linked());
            }
            let target = fs::read_link(dir.child(&name)).map_err(unreadable)?;
            let mut spliced = VecDeque::new();
            for part in target.components() {
                match part {
                    Component::Normal(next) => spliced.push_back(next.to_owned()),
                    Component::CurDir | Component::RootDir => {}
                    Component::ParentDir | Component::Prefix(_) => return Err(linked()),
                }
            }
            if target.is_absolute() {
                dir = Dir::root()?;
            }
            spliced.extend(pending);
            pending = spliced;
            continue;
        }
        if !seen.is_dir() {
            return Err(refuse(Exit::Usage, "the corpus is not a directory"));
        }
        dir = dir.enter(&name, &seen)?;
    }
    Ok(dir)
}

/// Opens `name` of `dir` without following a link, confirms it is the regular file that `seen`
/// (an `lstat`) described, and reads at most its size. The budgets are checked before the buffer
/// is allocated, and the directory must still be where it was after the read.
fn read_file(
    dir: &Dir,
    name: &str,
    seen: &fs::Metadata,
    budget: &mut Budget,
) -> anyhow::Result<Vec<u8>> {
    let size = seen.len();
    if size > MAX_FILE_BYTES {
        return Err(refuse(
            Exit::Preflight,
            "a corpus file is larger than one Data frame",
        ));
    }
    budget.documents += 1;
    budget.bytes = budget.bytes.saturating_add(size);
    if budget.documents > MAX_DOCUMENTS || budget.bytes > MAX_TOTAL_BYTES {
        return Err(over_budget());
    }
    let file = dir.open(name.as_ref(), seen)?;
    let data = read_open(&file, seen)?;
    dir.unmoved()?;
    Ok(data)
}

fn read_bounded(path: &Path, seen: &fs::Metadata) -> anyhow::Result<Vec<u8>> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(OPEN_FLAGS)
        .open(path)
        .map_err(|_| {
            refuse(
                Exit::Policy,
                "a corpus file cannot be opened without following links",
            )
        })?;
    let opened = file.metadata()?;
    if identity(&opened) != identity(seen) {
        return Err(changed());
    }
    read_open(&file, seen)
}

fn read_open(file: &fs::File, seen: &fs::Metadata) -> anyhow::Result<Vec<u8>> {
    let opened = file.metadata()?;
    if !opened.is_file() || opened.len() != seen.len() {
        return Err(changed());
    }
    let size = seen.len();
    let mut data = Vec::with_capacity(usize::try_from(size)?);
    // One byte more than the size detects a file that grows.
    file.take(size + 1).read_to_end(&mut data)?;
    if data.len() as u64 != size {
        return Err(changed());
    }
    Ok(data)
}

/// One directory of the depth-first walk. Only the ancestors of the current entry are open, so the
/// number of descriptors is bounded by the depth limit, never by the number of siblings.
struct Frame {
    dir: Dir,
    prefix: Vec<String>,
    names: Vec<(String, u64)>,
    next: usize,
}

/// Every regular file below `root`, by relative path. The first directory is the domain, and a
/// file at the root has the domain `default`. Top-level dot entries are skipped.
///
/// A symbolic link (the root, a user's link on the way to it, or anything below it) or a special
/// file is a policy refusal (exit 3), never followed; a corpus over the per-file, total, count or
/// directory-entry budget is a resource refusal (exit 5). Every name is examined and opened
/// relative to the descriptor of its directory, or by a path bound to that descriptor by identity
/// where the kernel offers no such lookup ([`Dir`]), and compared by device and inode with what
/// `lstat` saw, so a swap during the walk is refused instead of read.
pub(super) fn directory(root: &Path) -> anyhow::Result<Vec<Doc>> {
    directory_within(root, MAX_DIRECTORY_ENTRIES)
}

fn directory_within(root: &Path, max_entries: usize) -> anyhow::Result<Vec<Doc>> {
    let root = open_root(root)?;
    let mut budget = Budget {
        documents: 0,
        bytes: 0,
        entries: 0,
        max_entries,
    };
    let names = root.list(&mut budget)?;
    let mut docs = Vec::new();
    let mut stack = vec![Frame {
        dir: root,
        prefix: Vec::new(),
        names,
        next: 0,
    }];
    while let Some(frame) = stack.last_mut() {
        let Some((name, ino)) = frame.names.get(frame.next).cloned() else {
            stack.pop();
            continue;
        };
        frame.next += 1;
        let frame = &*frame;
        if frame.prefix.is_empty() && name.starts_with('.') {
            continue;
        }
        let seen = frame.dir.examine(name.as_ref())?;
        let kind = seen.file_type();
        if kind.is_symlink() {
            return Err(linked());
        }
        listed(&seen, ino)?;
        let mut parts = frame.prefix.clone();
        parts.push(name.clone());
        if kind.is_dir() {
            if parts.len() >= MAX_DEPTH {
                return Err(refuse(Exit::Preflight, "the corpus is nested too deeply"));
            }
            let dir = frame.dir.enter(name.as_ref(), &seen)?;
            let names = dir.list(&mut budget)?;
            stack.push(Frame {
                dir,
                prefix: parts,
                names,
                next: 0,
            });
        } else if kind.is_file() {
            let id = parts.join("/");
            let domain = match parts.as_slice() {
                [first, _, ..] => first.clone(),
                _ => "default".to_owned(),
            };
            if id.len() > MAX_ID_BYTES || domain.len() > MAX_DOMAIN_BYTES {
                return Err(refuse(
                    Exit::Usage,
                    "a corpus path or its first directory has too long a name",
                ));
            }
            let data = read_file(&frame.dir, &name, &seen, &mut budget)?;
            docs.push(Doc {
                id,
                domain,
                group: None,
                data,
            });
        } else {
            return Err(refuse(Exit::Policy, "the corpus contains a special file"));
        }
    }
    docs.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(docs)
}

// ---------------------------------------------------------------- the synthetic corpus

pub(super) struct SplitMix(pub(super) u64);

impl SplitMix {
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(super) fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }

    /// `None` only for an empty slice.
    pub(super) fn pick<'a, T>(&mut self, items: &'a [T]) -> Option<&'a T> {
        items.get(self.below(items.len()))
    }

    pub(super) fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A seeded synthetic corpus of two domains, for runs without a corpus directory. Its seed is
/// fixed, not the training seed, so the corpus and therefore its split are the same every time.
pub(super) fn synthetic(documents: usize) -> Vec<Doc> {
    const SUBJECTS: [&str; 8] = [
        "The river",
        "A small model",
        "The archive",
        "Our team",
        "The engine",
        "Every node",
        "The ledger",
        "A careful analyst",
    ];
    const VERBS: [&str; 8] = [
        "measures", "records", "compares", "predicts", "rejects", "keeps", "learns", "checks",
    ];
    const OBJECTS: [&str; 8] = [
        "the rate of change",
        "each sealed byte",
        "a new recipe",
        "the baseline",
        "its own error",
        "the quiet signal",
        "every claim",
        "the weekly totals",
    ];
    const REGIONS: [&str; 4] = ["north", "south", "east", "west"];
    let mut random = SplitMix(0x5EED_C0DE);
    (0..documents)
        .map(|index| {
            let domain = if index % 3 == 2 { "records" } else { "prose" };
            let mut text = format!("doc {index}. ");
            while text.len() < 320 {
                if domain == "prose" {
                    // A random number in every sentence keeps documents from sharing a span
                    // long enough to trip the worker's contamination audit (PE-02).
                    text.push_str(&format!(
                        "{} {} {} {}. ",
                        random.pick(&SUBJECTS).unwrap_or(&""),
                        random.pick(&VERBS).unwrap_or(&""),
                        random.pick(&OBJECTS).unwrap_or(&""),
                        random.below(10_000)
                    ));
                } else {
                    let id = random.below(10_000);
                    text.push_str(&format!(
                        "id={id:04};region={};units={};price={}.{:02}\n",
                        random.pick(&REGIONS).unwrap_or(&""),
                        random.below(500),
                        random.below(90) + 10,
                        random.below(100)
                    ));
                }
            }
            Doc {
                id: format!("{domain}-{index:05}"),
                domain: domain.to_owned(),
                group: None,
                data: text.into_bytes(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(id: &str, domain: &str, data: &[u8]) -> Doc {
        Doc {
            id: id.to_owned(),
            domain: domain.to_owned(),
            group: None,
            data: data.to_vec(),
        }
    }

    fn grouped(mut doc: Doc, group: &str) -> Doc {
        doc.group = Some(group.to_owned());
        doc
    }

    /// Values computed by `eval_gate.lock` and `eval_gate.bucket` of the worker.
    #[test]
    fn locks_and_buckets_match_the_worker() {
        let docs = [
            doc("b/2", "b", b"second text"),
            doc("a", "default", b"first"),
            doc("b/1", "b", &[b'x'; 70]),
        ];
        let lock = lock(INNER, &docs);
        assert_eq!(lock.version, 2);
        assert_eq!((lock.documents, lock.bytes), (3, 86));
        assert_eq!(
            lock.hash,
            "6c8b9d7424db53c3abb61ef4bf6bbcfe85fa2d5db29fd9bf23f2e02dca97647a"
        );
        assert_eq!(
            super::lock(FIT, &docs[..1]).hash,
            "13725bc17e89f3c71a591adcf142224d91ab1fb527b80c1253bf77e46246ee42"
        );
        assert_eq!(
            (
                bucket("doc-7", 42),
                bucket("prose-00004", 1),
                bucket("prose-00004", 2)
            ),
            (93, 3, 84)
        );
    }

    /// `11d`, High: group identity changed the clusters of the Sealed test without changing the
    /// lock or the freeze. Now a group is bound, a group-less corpus keeps its old hash, and the
    /// values match `eval_gate.lock` of the worker.
    #[test]
    fn a_source_group_changes_the_lock_and_the_fingerprint() {
        let docs = [
            doc("b/2", "b", b"second text"),
            doc("a", "default", b"first"),
            doc("b/1", "b", &[b'x'; 70]),
        ];
        let one = [
            grouped(docs[0].clone(), "src-1"),
            docs[1].clone(),
            grouped(docs[2].clone(), "src-1"),
        ];
        let two = [
            grouped(docs[0].clone(), "src-1"),
            docs[1].clone(),
            grouped(docs[2].clone(), "src-2"),
        ];
        assert_eq!(
            lock(INNER, &docs).hash,
            "6c8b9d7424db53c3abb61ef4bf6bbcfe85fa2d5db29fd9bf23f2e02dca97647a"
        );
        assert_eq!(
            lock(INNER, &one).hash,
            "ab99988e398755032037d4810ee45600168a57e3815955723a8cc2e2c4d4cec4"
        );
        assert_eq!(
            lock(INNER, &two).hash,
            "78140b68515ee60154fbb15581ba18522a081b7d55360d761dd6e461f1201c36"
        );
        assert_ne!(fingerprint(&docs), fingerprint(&one));
        assert_ne!(fingerprint(&one), fingerprint(&two));
        assert_eq!((source_clusters(&one), source_clusters(&two)), (2, 3));
        let index = cluster_index(&one);
        assert_eq!(
            index["b/1"],
            "c:1e89e01b1ec864072f1bb093563d286e2b2ec6cf69b6e6f4e594b2d7371e16dc"
        );
        assert_eq!(index["b/1"], index["b/2"]);
        // An empty or oversized group is refused before anything is hashed.
        assert!(dedupe(vec![grouped(doc("x", "d", b"1"), "")]).is_err());
        let long = "g".repeat(MAX_GROUP_BYTES + 1);
        assert!(dedupe(vec![grouped(doc("x", "d", b"1"), &long)]).is_err());
    }

    /// `11d`, High: twelve identical documents under twelve groups gave `p = .000244`. They are
    /// one connected component of shared content, so one cluster, whatever the groups say.
    #[test]
    fn identical_content_and_shared_groups_are_one_cluster() {
        let twelve: Vec<Doc> = (0..12)
            .map(|i| {
                grouped(
                    doc(&format!("d{i:02}"), "default", b"same text"),
                    &format!("g{i}"),
                )
            })
            .collect();
        assert_eq!(source_clusters(&twelve), 1);
        assert_eq!(
            cluster_index(&twelve)["d00"],
            "c:8390c0bb20709307e3db795e90308f27d7855e69c5d56e943071ead67d4a0ac8"
        );
        // A chain: a~b by content, b~c by group, so all three are one; an empty document counts
        // for nothing.
        let chain = [
            doc("a", "d", b"shared"),
            grouped(doc("b", "d", b"shared"), "s"),
            grouped(doc("c", "d", b"other"), "s"),
            doc("d", "d", b"alone"),
            doc("e", "d", b""),
        ];
        assert_eq!(source_clusters(&chain), 2);
    }

    /// P5-C2a-fix3 #12: twelve sources, each with its own text and one copy of a shared paragraph,
    /// are one connected component. Dedupe ran first and dropped eleven copies, the only links, so
    /// the Sealed test saw 12 clusters, and the split by ID spread them over all three partitions.
    /// The values match `eval_gate` of the worker (its test of the same name).
    #[test]
    fn fix3_12_one_component_that_split_into_twelve_stays_one_cluster_on_one_side() {
        let mut docs = Vec::new();
        for i in 0..12 {
            let source = format!("source-{i:02}");
            let text = format!("text of source {i}");
            docs.push(grouped(
                doc(&format!("text-{i:02}"), "default", text.as_bytes()),
                &source,
            ));
            docs.push(grouped(
                doc(&format!("copy-{i:02}"), "default", b"one shared paragraph"),
                &source,
            ));
        }
        for i in 0..40 {
            let text = format!("an unrelated document {i}");
            docs.push(doc(&format!("other-{i:02}"), "default", text.as_bytes()));
        }
        let component: BTreeSet<String> = docs
            .iter()
            .filter(|d| d.group.is_some())
            .map(|d| d.id.clone())
            .collect();
        let side = |b: u64| match b {
            b if b >= 100 - VAULT_PERCENT => SEALED,
            b if b < INNER_BUCKETS => INNER,
            _ => FIT,
        };
        // The old order: drop the copies, then find clusters among what is left.
        let old: Vec<Doc> = docs
            .iter()
            .filter(|d| component.contains(&d.id))
            .filter(|d| !d.id.starts_with("copy-") || d.id == "copy-00")
            .cloned()
            .collect();
        assert_eq!(source_clusters(&old), 12);
        let sides: BTreeSet<&str> = old.iter().map(|d| side(bucket(&d.id, 1))).collect();
        assert_eq!(sides.len(), 3);

        let (kept, dropped) = dedupe(docs.clone()).unwrap();
        assert_eq!(dropped, 11);
        let key = "c:09dfa1eb406568a519414ac2766b425062fac52f985e3a734cb32e37942107e7";
        for d in &kept {
            let expected = component.contains(&d.id).then_some(key);
            assert_eq!(d.group.as_deref(), expected, "{}", d.id);
        }
        assert_eq!(cluster_index(&docs)["text-07"], key);

        let parts = split(kept.clone(), 1).unwrap();
        assert!(
            parts
                .fit
                .iter()
                .chain(&parts.inner)
                .all(|d| !component.contains(&d.id))
        );
        let sealed: Vec<&Doc> = parts
            .sealed
            .iter()
            .filter(|d| component.contains(&d.id))
            .collect();
        assert_eq!(sealed.len(), 13);
        assert_eq!(source_clusters(&parts.sealed), 16); // the component and 15 others
        let pinned = [
            (
                lock(FIT, &parts.fit),
                (14, 329),
                "1d3d37b54b3a1e0d95bbc55d454db1d00e3eb951d24b28d7d5a769515f5bd9fc",
            ),
            (
                lock(INNER, &parts.inner),
                (11, 263),
                "863396bb602ee8337f17df26389fd6bab5f961a1811ba75575b77eb020b83296",
            ),
            (
                lock(SEALED, &parts.sealed),
                (28, 572),
                "0b25eb2c1f40f023bc855dbf9be94d28efd6415f27f31d804426ca8577b5a99f",
            ),
        ];
        for (lock, counts, hash) in pinned {
            assert_eq!((lock.documents, lock.bytes), counts, "{}", lock.partition);
            assert_eq!(lock.hash, hash, "{}", lock.partition);
        }
        // The lock binds the membership: with their sources' own group names, which no longer
        // join them, the Sealed documents are 27 clusters and another lock.
        let named: BTreeMap<&str, Option<String>> = docs
            .iter()
            .map(|d| (d.id.as_str(), d.group.clone()))
            .collect();
        let renamed: Vec<Doc> = parts
            .sealed
            .iter()
            .map(|d| Doc {
                group: named[d.id.as_str()].clone(),
                ..d.clone()
            })
            .collect();
        assert_eq!(source_clusters(&renamed), 27);
        assert_ne!(
            lock(SEALED, &renamed).hash,
            lock(SEALED, &parts.sealed).hash
        );

        // The pipeline's own split seed keeps the component on one side too.
        let parts = split(kept.clone(), split_seed(&fingerprint(&kept))).unwrap();
        let holding = [&parts.fit, &parts.inner, &parts.sealed]
            .iter()
            .filter(|part| part.iter().any(|d| component.contains(&d.id)))
            .count();
        assert_eq!(holding, 1);
    }

    /// The domain is bound (`11c`: domain changes left the v1 lock unchanged).
    #[test]
    fn a_lock_binds_the_domain_and_the_partition() {
        let a = [doc("x", "prose", b"same bytes")];
        let b = [doc("x", "records", b"same bytes")];
        assert_ne!(lock(FIT, &a).hash, lock(FIT, &b).hash);
        assert_ne!(lock(FIT, &a).hash, lock(INNER, &a).hash);
    }

    /// `11c`, High: document `4` was Sealed with seed 1 and Fit with seed 2. Now the split seed
    /// comes from the corpus, and the training seed is not an input of anything here.
    #[test]
    fn sealed_membership_does_not_depend_on_the_training_seed() {
        let (docs, dropped) = dedupe(synthetic(160)).unwrap();
        assert_eq!(dropped, 0);
        let print = fingerprint(&docs);
        let seed = split_seed(&print);
        let first = split(docs.clone(), seed).unwrap();
        let again = split(docs.clone(), split_seed(&fingerprint(&docs))).unwrap();
        assert_eq!(lock(SEALED, &first.sealed), lock(SEALED, &again.sealed));
        let total = first.fit.len() + first.inner.len() + first.sealed.len();
        assert_eq!(total, 160);
        let sealed: BTreeSet<_> = first.sealed.iter().map(|d| &d.id).collect();
        assert!(
            first
                .fit
                .iter()
                .chain(&first.inner)
                .all(|d| !sealed.contains(&d.id))
        );
        assert!(
            (40..=90).contains(&first.sealed.len()),
            "{}",
            first.sealed.len()
        );
    }

    /// Identical content under two IDs counts once, so it cannot straddle the Vault (`11c`).
    #[test]
    fn duplicate_content_is_kept_once_and_duplicate_ids_are_refused() {
        let docs = vec![
            doc("b", "d", b"copy"),
            doc("a", "d", b"copy"),
            doc("c", "d", b"other"),
        ];
        let (kept, dropped) = dedupe(docs).unwrap();
        assert_eq!(dropped, 1);
        assert_eq!(
            kept.iter().map(|d| d.id.as_str()).collect::<Vec<_>>(),
            ["a", "c"]
        );
        assert!(dedupe(vec![doc("a", "d", b"1"), doc("a", "d", b"2")]).is_err());
        // The fingerprint ignores the order of arrival.
        let one = fingerprint(&[doc("a", "d", b"1"), doc("b", "d", b"2")]);
        let two = fingerprint(&[doc("b", "d", b"2"), doc("a", "d", b"1")]);
        assert_eq!(one, two);
    }

    #[test]
    fn the_loader_refuses_links_and_reads_regular_files_only() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("corpus");
        fs::create_dir_all(root.join("prose")).unwrap();
        fs::write(root.join("prose/a.txt"), b"alpha").unwrap();
        fs::write(root.join("top.txt"), b"top").unwrap();
        fs::write(root.join(".hidden"), b"skip").unwrap();
        let docs = directory(&root).unwrap();
        let ids: Vec<_> = docs
            .iter()
            .map(|d| (d.id.as_str(), d.domain.as_str()))
            .collect();
        assert_eq!(ids, [("prose/a.txt", "prose"), ("top.txt", "default")]);

        std::os::unix::fs::symlink(root.join("top.txt"), root.join("prose/link.txt")).unwrap();
        let error = directory(&root).unwrap_err();
        assert_eq!(crate::exit::exit_of(&error), Exit::Policy, "{error}");
        fs::remove_file(root.join("prose/link.txt")).unwrap();

        let linked = dir.path().join("linked");
        std::os::unix::fs::symlink(&root, &linked).unwrap();
        let error = directory(&linked).unwrap_err();
        assert_eq!(crate::exit::exit_of(&error), Exit::Policy, "{error}");
    }

    /// `11e`, 11c corpus confinement: a directory replaced by a link while the walk holds it is
    /// never followed. On Linux the lookup is relative to the held descriptor; on macOS
    /// `O_NOFOLLOW_ANY` refuses the link. Either way the file outside is never read.
    #[test]
    fn a_directory_swapped_for_a_link_during_the_walk_is_never_followed() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("corpus");
        let outside = dir.path().join("outside");
        fs::create_dir_all(root.join("sub")).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(root.join("sub/a.txt"), b"alpha").unwrap();
        fs::write(outside.join("a.txt"), b"secret").unwrap();
        let top = open_root(&root).unwrap();
        let sub = top
            .enter("sub".as_ref(), &top.examine("sub".as_ref()).unwrap())
            .unwrap();
        let seen = sub.examine("a.txt".as_ref()).unwrap();
        fs::rename(root.join("sub"), root.join("moved")).unwrap();
        std::os::unix::fs::symlink(&outside, root.join("sub")).unwrap();
        let mut budget = Budget {
            documents: 0,
            bytes: 0,
            entries: 0,
            max_entries: 10,
        };
        match sub.open("a.txt".as_ref(), &seen) {
            Ok(file) => {
                // Only Linux reaches the file through the descriptor of the directory that was
                // listed (`/proc/self/fd`), which the rename moved: the bytes are still the
                // listed file's, never the link target's.
                assert_eq!(std::env::consts::OS, "linux", "followed the swapped link");
                assert_eq!(read_open(&file, &seen).unwrap(), b"alpha");
            }
            Err(error) => assert_eq!(crate::exit::exit_of(&error), Exit::Policy, "{error}"),
        }
        // The loader refuses the moved directory instead of reading on.
        let error = read_file(&sub, "a.txt", &seen, &mut budget).unwrap_err();
        assert_eq!(crate::exit::exit_of(&error), Exit::Policy, "{error}");
        let error = directory(&root).unwrap_err();
        assert_eq!(crate::exit::exit_of(&error), Exit::Policy, "{error}");
    }

    fn budget() -> Budget {
        Budget {
            documents: 0,
            bytes: 0,
            entries: 0,
            max_entries: 100,
        }
    }

    /// P5-C2a-fix3 #13, measured on the machine that runs it: does `<fd>/<name>` under the
    /// descriptor directory resolve `name` inside the held directory, and does `O_NOFOLLOW` then
    /// refuse a link? On Linux (`/proc/self/fd`) both hold. On macOS `/dev/fd/<fd>` only
    /// duplicates the descriptor: a name below it does not exist and it cannot be listed. So
    /// `Dir` looks names up by path there, and `O_NOFOLLOW_ANY` refuses a link anywhere in it.
    #[test]
    fn fix3_13_dev_fd_resolves_children_only_on_linux() {
        use std::os::fd::AsRawFd;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("corpus");
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("a.txt"), b"alpha").unwrap();
        std::os::unix::fs::symlink(root.join("a.txt"), root.join("link")).unwrap();
        let held = open_root(&root).unwrap();
        let base = if cfg!(target_os = "linux") {
            "/proc/self/fd"
        } else {
            "/dev/fd"
        };
        let via = PathBuf::from(format!("{base}/{}", held.file.as_raw_fd()));
        let open = |name: &str| {
            OpenOptions::new()
                .read(true)
                .custom_flags(flags::NOFOLLOW)
                .open(via.join(name))
        };
        match std::env::consts::OS {
            "linux" => {
                let mut bytes = Vec::new();
                open("a.txt").unwrap().read_to_end(&mut bytes).unwrap();
                assert_eq!(bytes, b"alpha");
                assert!(open("link").is_err());
                assert_eq!(fs::read_dir(&via).unwrap().count(), 2);
            }
            "macos" => {
                assert_eq!(open("a.txt").unwrap_err().kind(), io::ErrorKind::NotFound);
                assert_eq!(open("link").unwrap_err().kind(), io::ErrorKind::NotFound);
                assert!(fs::read_dir(&via).is_err());
                // `/dev/fd/<fd>` itself is the held directory again, not a lookup below it.
                let again = fs::File::open(&via).unwrap().metadata().unwrap();
                assert_eq!(identity(&again), held.identity);
                // The path lookup: a plain file opens; a link as the last component or as a
                // directory on the way is refused; the two flags together are `EINVAL`.
                let any = |path: &Path| {
                    OpenOptions::new()
                        .read(true)
                        .custom_flags(flags::NO_LINKS)
                        .open(path)
                };
                assert!(any(&held.path.join("a.txt")).is_ok());
                assert!(any(&held.path.join("link")).is_err());
                std::os::unix::fs::symlink(&held.path, held.path.join("loop")).unwrap();
                assert!(fs::File::open(held.path.join("loop/a.txt")).is_ok());
                assert!(any(&held.path.join("loop/a.txt")).is_err());
                let both = OpenOptions::new()
                    .read(true)
                    .custom_flags(flags::NO_LINKS | flags::NOFOLLOW)
                    .open(held.path.join("a.txt"))
                    .unwrap_err();
                assert_eq!(both.kind(), io::ErrorKind::InvalidInput);
            }
            _ => {}
        }
    }

    /// P5-C2a-fix3 #13: a link to a file outside the corpus is refused, never read.
    #[test]
    fn fix3_13_a_symlinked_file_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("corpus");
        fs::create_dir_all(root.join("prose")).unwrap();
        fs::write(root.join("prose/a.txt"), b"alpha").unwrap();
        fs::write(dir.path().join("secret.txt"), b"secret").unwrap();
        std::os::unix::fs::symlink(dir.path().join("secret.txt"), root.join("prose/b.txt"))
            .unwrap();
        let error = directory(&root).unwrap_err();
        assert_eq!(crate::exit::exit_of(&error), Exit::Policy, "{error}");
    }

    /// P5-C2a-fix3 #13: a link to a directory outside the corpus is refused, never walked.
    #[test]
    fn fix3_13_a_symlinked_directory_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("corpus");
        let outside = dir.path().join("outside");
        fs::create_dir_all(root.join("prose")).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(root.join("prose/a.txt"), b"alpha").unwrap();
        fs::write(outside.join("b.txt"), b"secret").unwrap();
        std::os::unix::fs::symlink(&outside, root.join("records")).unwrap();
        let error = directory(&root).unwrap_err();
        assert_eq!(crate::exit::exit_of(&error), Exit::Policy, "{error}");
    }

    /// P5-C2a-fix3 #13: `sub` is listed and examined as a directory, then swapped for a link to
    /// a directory outside before it is opened. The open refuses it on every platform, a later
    /// `lstat` sees the link, and the walk never reads the outside file.
    #[test]
    fn fix3_13_a_directory_swapped_for_a_link_between_listing_and_opening_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("corpus");
        let outside = dir.path().join("outside");
        fs::create_dir_all(root.join("sub")).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(root.join("sub/a.txt"), b"alpha").unwrap();
        fs::write(outside.join("a.txt"), b"secret").unwrap();
        let top = open_root(&root).unwrap();
        let names = top.list(&mut budget()).unwrap();
        let [(name, ino)] = names.as_slice() else {
            panic!("{names:?}")
        };
        let seen = top.examine(name.as_ref()).unwrap();
        listed(&seen, *ino).unwrap();
        assert!(seen.is_dir());
        fs::rename(root.join("sub"), root.join("moved")).unwrap();
        std::os::unix::fs::symlink(&outside, root.join("sub")).unwrap();
        let Err(error) = top.enter(name.as_ref(), &seen) else {
            panic!("entered the swapped link")
        };
        assert_eq!(crate::exit::exit_of(&error), Exit::Policy, "{error}");
        assert!(top.examine(name.as_ref()).unwrap().file_type().is_symlink());
        let error = directory(&root).unwrap_err();
        assert_eq!(crate::exit::exit_of(&error), Exit::Policy, "{error}");
    }

    /// P5-C2a-fix3 #13: the directory being walked is renamed and replaced by another real
    /// directory holding a file of the same name and size. Linux still reads the held directory's
    /// file through its descriptor. A path lookup (macOS) reaches the replacement, and is refused:
    /// the `lstat` is not the listed inode, and the parent path no longer names the held
    /// descriptor before the open. After the read, every platform refuses the moved directory.
    #[test]
    fn fix3_13_a_walked_directory_replaced_by_another_directory_is_detected() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("corpus");
        fs::create_dir_all(root.join("sub")).unwrap();
        fs::write(root.join("sub/a.txt"), b"alpha").unwrap();
        let top = open_root(&root).unwrap();
        let sub = top
            .enter("sub".as_ref(), &top.examine("sub".as_ref()).unwrap())
            .unwrap();
        let names = sub.list(&mut budget()).unwrap();
        let [(name, ino)] = names.as_slice() else {
            panic!("{names:?}")
        };
        fs::rename(root.join("sub"), root.join("moved")).unwrap();
        fs::create_dir(root.join("sub")).unwrap();
        fs::write(root.join("sub/a.txt"), b"other").unwrap();
        let seen = sub.examine(name.as_ref()).unwrap();
        if BY_PATH {
            assert_ne!(seen.ino(), *ino);
            let error = listed(&seen, *ino).unwrap_err();
            assert_eq!(crate::exit::exit_of(&error), Exit::Policy, "{error}");
            let error = sub.open(name.as_ref(), &seen).unwrap_err();
            assert_eq!(crate::exit::exit_of(&error), Exit::Policy, "{error}");
        } else {
            listed(&seen, *ino).unwrap();
            let file = sub.open(name.as_ref(), &seen).unwrap();
            assert_eq!(read_open(&file, &seen).unwrap(), b"alpha");
        }
        let error = read_file(&sub, name, &seen, &mut budget()).unwrap_err();
        assert_eq!(crate::exit::exit_of(&error), Exit::Policy, "{error}");
    }

    /// P5-C2a-fix3 #13: ordinary nested files load with their bytes, IDs and domains, a dot name
    /// below the top level included, through the root-owned links of the temporary directory.
    #[test]
    fn fix3_13_ordinary_nested_files_are_read() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("corpus");
        fs::create_dir_all(root.join("prose/deep/er")).unwrap();
        fs::create_dir_all(root.join("records")).unwrap();
        fs::create_dir_all(root.join("empty")).unwrap();
        fs::write(root.join("prose/a.txt"), b"alpha").unwrap();
        fs::write(root.join("prose/.kept"), b"dot below the top").unwrap();
        fs::write(root.join("prose/deep/er/b.txt"), b"beta").unwrap();
        fs::write(root.join("records/c.csv"), b"x,y\n1,2\n").unwrap();
        fs::write(root.join("top.txt"), b"top").unwrap();
        fs::write(root.join(".hidden"), b"skip").unwrap();
        let docs = directory(&root).unwrap();
        let got: Vec<(&str, &str, &[u8])> = docs
            .iter()
            .map(|d| (d.id.as_str(), d.domain.as_str(), d.data.as_slice()))
            .collect();
        assert_eq!(
            got,
            [
                ("prose/.kept", "prose", b"dot below the top".as_slice()),
                ("prose/a.txt", "prose", b"alpha".as_slice()),
                ("prose/deep/er/b.txt", "prose", b"beta".as_slice()),
                ("records/c.csv", "records", b"x,y\n1,2\n".as_slice()),
                ("top.txt", "default", b"top".as_slice()),
            ]
        );
    }

    /// A user's link on the way to the root is refused; root-owned system links (`/var` on macOS,
    /// where the temporary directory lives) are followed, so an ordinary path still loads.
    #[test]
    fn the_root_is_reached_without_following_a_link_a_user_made() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real");
        fs::create_dir_all(real.join("corpus")).unwrap();
        fs::write(real.join("corpus/a.txt"), b"alpha").unwrap();
        assert_eq!(directory(&real.join("corpus")).unwrap().len(), 1);
        std::os::unix::fs::symlink(&real, dir.path().join("via")).unwrap();
        let error = directory(&dir.path().join("via/corpus")).unwrap_err();
        assert_eq!(crate::exit::exit_of(&error), Exit::Policy, "{error}");
        // `..` is resolved by name, as `os.path.abspath` does.
        let dotted = real.join("corpus/../corpus");
        assert_eq!(directory(&dotted).unwrap().len(), 1);
    }

    /// `11e`: the entry limit was per directory, so many directories could be listed without
    /// bound. Every name of every listing now counts.
    #[test]
    fn every_listed_name_counts_against_one_entry_budget() {
        let dir = tempfile::tempdir().unwrap();
        for sub in ["a", "b"] {
            fs::create_dir_all(dir.path().join(sub)).unwrap();
            fs::write(dir.path().join(sub).join("x.txt"), b"x").unwrap();
        }
        assert_eq!(directory_within(dir.path(), 4).unwrap().len(), 2);
        let error = directory_within(dir.path(), 3).unwrap_err();
        assert_eq!(crate::exit::exit_of(&error), Exit::Preflight, "{error}");
    }

    #[test]
    fn a_file_over_the_budget_is_refused_before_it_is_read() {
        let dir = tempfile::tempdir().unwrap();
        let file = fs::File::create(dir.path().join("big.bin")).unwrap();
        file.set_len(MAX_FILE_BYTES + 1).unwrap();
        let error = directory(dir.path()).unwrap_err();
        assert_eq!(crate::exit::exit_of(&error), Exit::Preflight, "{error}");
    }

    #[test]
    fn a_pinned_split_is_created_private_and_then_enforced() {
        let dir = tempfile::tempdir().unwrap();
        let splits = dir.path().join("splits");
        let record = SplitRecord {
            schema_version: 1,
            dataset_fingerprint: "ab".repeat(32),
            split_seed: 7,
            fit: "1".repeat(64),
            inner_holdout: "2".repeat(64),
            sealed_vault: "3".repeat(64),
        };
        assert!(pin_split(&splits, &record).unwrap());
        assert!(!pin_split(&splits, &record).unwrap());
        let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&splits), 0o700);
        assert_eq!(
            mode(&splits.join(format!("{}.json", record.dataset_fingerprint))),
            0o600
        );
        let moved = SplitRecord {
            sealed_vault: "4".repeat(64),
            ..record
        };
        let error = pin_split(&splits, &moved).unwrap_err();
        assert_eq!(crate::exit::exit_of(&error), Exit::Policy);
    }
}
