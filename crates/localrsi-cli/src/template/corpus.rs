//! Documents, the split and the locks of `pretrain-research`, in the version-2 shapes of
//! `workers/pretrain-runner/README.md` (`11c`, sections 1 and 2).
//!
//! The order is fixed: load, drop duplicate content, fingerprint the corpus, derive the split
//! seed from that fingerprint, split, lock. The training seed appears nowhere in it, so a new
//! training seed can never move a document into or out of the Sealed Vault.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, DirBuilder, OpenOptions, Permissions},
    io::{self, Read, Write},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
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
const MAX_ID_BYTES: usize = 4096;
const MAX_DOMAIN_BYTES: usize = 64;
const MAX_RECORD_BYTES: u64 = 64 * 1024;

/// `O_NOFOLLOW | O_NONBLOCK`. The `(dev, ino)` comparison after the open is what guarantees that
/// the file read is the regular file that was checked; the flags make the common case fail early.
#[cfg(target_os = "macos")]
const OPEN_FLAGS: i32 = 0x0100 | 0x0004;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const OPEN_FLAGS: i32 = 0o400_000 | 0o4_000;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const OPEN_FLAGS: i32 = 0o100_000 | 0o4_000;
#[cfg(not(any(
    target_os = "macos",
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
)))]
const OPEN_FLAGS: i32 = 0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Doc {
    pub(super) id: String,
    pub(super) domain: String,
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

// ---------------------------------------------------------------- dedupe, fingerprint, split

/// Identical content counts once: the smallest ID of every digest is kept (`eval_gate.dedupe`).
/// Runs before the split, so two copies of one text can never land on both sides of the Vault.
/// Returns the kept documents sorted by ID and the number dropped. A repeated ID is refused.
pub(super) fn dedupe(docs: Vec<Doc>) -> anyhow::Result<(Vec<Doc>, usize)> {
    let total = docs.len();
    let mut ids = BTreeSet::new();
    let mut best: BTreeMap<[u8; 32], Doc> = BTreeMap::new();
    for doc in docs {
        if !ids.insert(doc.id.clone()) {
            return Err(refuse(
                Exit::Usage,
                format!("duplicate document `{}`", doc.id),
            ));
        }
        let digest = doc.digest();
        let keep = best.get(&digest).is_none_or(|held| doc.id < held.id);
        if keep {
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
pub(super) fn fingerprint(docs: &[Doc]) -> [u8; 32] {
    let mut ordered: Vec<&Doc> = docs.iter().collect();
    ordered.sort_by(|a, b| a.id.cmp(&b.id));
    let digests: Vec<[u8; 32]> = ordered.iter().map(|doc| doc.digest()).collect();
    let mut counts = Vec::with_capacity(16);
    counts.extend_from_slice(&(ordered.len() as u64).to_le_bytes());
    counts.extend_from_slice(&total_bytes(&ordered).to_le_bytes());
    let mut parts: Vec<&[u8]> = Vec::with_capacity(3 * ordered.len() + 1);
    for (doc, digest) in ordered.iter().zip(&digests) {
        parts.extend([doc.id.as_bytes(), doc.domain.as_bytes(), digest.as_slice()]);
    }
    parts.push(&counts);
    hash_parts("localrsi.pretrain.dataset.v2", &parts)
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
/// `docs` must already be deduplicated.
pub(super) fn split(docs: Vec<Doc>, split_seed: u64) -> anyhow::Result<Split> {
    let mut out = Split {
        fit: Vec::new(),
        inner: Vec::new(),
        sealed: Vec::new(),
    };
    for doc in docs {
        match bucket(&doc.id, split_seed) {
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
/// then the counts. The domain is bound because it steers the curriculum sampler.
pub(super) fn lock(partition: &str, docs: &[Doc]) -> CorpusLock {
    let mut ordered: Vec<&Doc> = docs.iter().collect();
    ordered.sort_by(|a, b| a.id.cmp(&b.id));
    let digests: Vec<[u8; 32]> = ordered.iter().map(|doc| doc.digest()).collect();
    let total = total_bytes(&ordered);
    let mut counts = Vec::with_capacity(16);
    counts.extend_from_slice(&(ordered.len() as u64).to_le_bytes());
    counts.extend_from_slice(&total.to_le_bytes());
    let mut parts: Vec<&[u8]> = Vec::with_capacity(3 * ordered.len() + 2);
    parts.push(partition.as_bytes());
    for (doc, digest) in ordered.iter().zip(&digests) {
        parts.extend([doc.id.as_bytes(), doc.domain.as_bytes(), digest.as_slice()]);
    }
    parts.push(&counts);
    CorpusLock {
        version: LOCK_VERSION,
        partition: partition.to_owned(),
        documents: ordered.len() as u64,
        bytes: total,
        hash: hex(&hash_parts("localrsi.pretrain.lock.v2", &parts)),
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

struct Budget {
    documents: usize,
    bytes: u64,
}

/// Opens `path` without following a link, confirms it is the regular file that `seen` (an
/// `lstat`) described, and reads at most its size. The budgets are checked before the buffer is
/// allocated.
fn read_file(path: &Path, seen: &fs::Metadata, budget: &mut Budget) -> anyhow::Result<Vec<u8>> {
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
        return Err(refuse(
            Exit::Preflight,
            "the corpus exceeds the document or byte budget",
        ));
    }
    read_bounded(path, seen)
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
    if !opened.is_file()
        || (opened.dev(), opened.ino()) != (seen.dev(), seen.ino())
        || opened.len() != seen.len()
    {
        return Err(changed());
    }
    let size = seen.len();
    let mut data = Vec::with_capacity(usize::try_from(size)?);
    // One byte more than the size detects a file that grows.
    (&file).take(size + 1).read_to_end(&mut data)?;
    if data.len() as u64 != size {
        return Err(changed());
    }
    Ok(data)
}

/// Every regular file below `root`, by relative path. The first directory is the domain, and a
/// file at the root has the domain `default`. Top-level dot entries are skipped.
///
/// A symbolic link (the root or anything below it) or a special file is a policy refusal (exit
/// 3), never followed; a corpus over the per-file, total or count budget is a resource refusal
/// (exit 5). Every directory is listed and then checked again to be the directory that was
/// checked before, and every file is opened without following links and compared by device and
/// inode with what `lstat` saw, so a swap during the walk is refused instead of read.
pub(super) fn directory(root: &Path) -> anyhow::Result<Vec<Doc>> {
    let meta = fs::symlink_metadata(root).map_err(unreadable)?;
    if meta.file_type().is_symlink() {
        return Err(refuse(
            Exit::Policy,
            "the corpus directory is a symbolic link",
        ));
    }
    if !meta.is_dir() {
        return Err(refuse(Exit::Usage, "the corpus is not a directory"));
    }
    let mut budget = Budget {
        documents: 0,
        bytes: 0,
    };
    let mut docs = Vec::new();
    let mut stack: Vec<(PathBuf, Vec<String>, (u64, u64))> =
        vec![(root.to_owned(), Vec::new(), (meta.dev(), meta.ino()))];
    while let Some((dir, prefix, identity)) = stack.pop() {
        let mut names = Vec::new();
        for entry in fs::read_dir(&dir).map_err(unreadable)? {
            let name = entry.map_err(unreadable)?.file_name();
            let name = name
                .into_string()
                .map_err(|_| refuse(Exit::Usage, "a corpus file name is not valid UTF-8"))?;
            names.push(name);
            if names.len() > MAX_DOCUMENTS {
                return Err(refuse(
                    Exit::Preflight,
                    "the corpus exceeds the document or byte budget",
                ));
            }
        }
        let listed = fs::symlink_metadata(&dir).map_err(unreadable)?;
        if listed.file_type().is_symlink() || (listed.dev(), listed.ino()) != identity {
            return Err(changed());
        }
        names.sort();
        for name in names {
            if prefix.is_empty() && name.starts_with('.') {
                continue;
            }
            let path = dir.join(&name);
            let meta = fs::symlink_metadata(&path).map_err(unreadable)?;
            let kind = meta.file_type();
            let mut parts = prefix.clone();
            parts.push(name);
            if kind.is_symlink() {
                return Err(refuse(Exit::Policy, "the corpus contains a symbolic link"));
            }
            if kind.is_dir() {
                if parts.len() >= MAX_DEPTH {
                    return Err(refuse(Exit::Preflight, "the corpus is nested too deeply"));
                }
                stack.push((path, parts, (meta.dev(), meta.ino())));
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
                let data = read_file(&path, &meta, &mut budget)?;
                docs.push(Doc { id, domain, data });
            } else {
                return Err(refuse(Exit::Policy, "the corpus contains a special file"));
            }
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
            data: data.to_vec(),
        }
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
