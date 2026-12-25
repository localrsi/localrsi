//! Adapter files under the project directory, their promotion history, and rollback (FR-076,
//! FR-077).
//!
//! ```text
//! adapters/<hash>/<file>.safetensors   imported once, never changed
//! adapters/<hash>/ancestry.json        the databases it and its parents were trained on
//! adapters/promotions.jsonl            which adapter was active when, in order
//! ```

use std::{
    collections::BTreeSet,
    fs,
    io::Write,
    path::{Component, Path, PathBuf},
};

use localrsi_types::{
    error::{StoreError, SwarmError, TrainerError},
    id::ContentHash,
    inference::LoraAdapterRef,
    store::ProjectStore,
};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

const LOG: &str = "promotions.jsonl";
const ANCESTRY: &str = "ancestry.json";

/// `11b`, P2-M10: what an adapter has seen. A database in here is never held out to judge the
/// adapter or one of its descendants.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Ancestry {
    schema_version: u32,
    adapter: ContentHash,
    /// Sorted.
    databases: Vec<ContentHash>,
}

/// `LoraAdapterRef::adapter_hash` of a safetensors file. The same function as in
/// `localrsi-inference`, which refuses to load an adapter whose bytes do not match.
#[must_use]
pub fn adapter_hash(file: &[u8]) -> ContentHash {
    ContentHash::of_parts("localrsi.adapter.v1", &[file])
}

fn bad(reason: impl Into<String>) -> SwarmError {
    TrainerError::Checkpoint {
        reason: reason.into(),
    }
    .into()
}

/// Error kinds only: the messages of the system hold absolute paths.
fn io(what: &'static str) -> impl Fn(std::io::Error) -> SwarmError {
    move |error| bad(format!("{what}: {}", error.kind()))
}

pub(crate) fn is_plain(path: &str) -> bool {
    !path.is_empty()
        && Path::new(path)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}

/// Runs file work off the async threads.
pub(crate) async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, SwarmError> + Send + 'static,
) -> Result<T, SwarmError> {
    match tokio::task::spawn_blocking(work).await {
        Ok(result) => result,
        Err(_) => Err(SwarmError::Cancelled),
    }
}

/// Writes `bytes` so that a crash leaves the old file or the new one. The file is `0600` and new
/// directories are `0700` (LOG-05, NFR-018).
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), SwarmError> {
    let folder = path
        .parent()
        .ok_or_else(|| bad("the file has no directory"))?;
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    let mut options = fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    }
    builder.create(folder).map_err(io("create directory"))?;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let temporary = folder.join(format!(".{name}.{}.tmp", std::process::id()));
    let write = || {
        let mut file = options.open(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&temporary, path)?;
        fs::File::open(folder)?.sync_all()
    };
    write().map_err(io("write file"))
}

/// The bytes are well formed and hold LoRA matrices of the stated rank, and nothing else.
fn check_header(bytes: &[u8], rank: u32) -> Result<(), SwarmError> {
    let (_, metadata) = SafeTensors::read_metadata(bytes)
        .map_err(|_| bad("the adapter is not valid safetensors"))?;
    let tensors = metadata.tensors();
    if tensors.is_empty() {
        return Err(bad("the adapter has no tensor"));
    }
    for (name, info) in tensors {
        if !name.to_ascii_lowercase().contains("lora_") {
            return Err(bad("the adapter holds a tensor that is not LoRA"));
        }
        if info.shape.len() == 2 && !info.shape.contains(&(rank as usize)) {
            return Err(bad(format!(
                "the adapter holds a matrix whose rank is not {rank}"
            )));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Action {
    Promote,
    Rollback,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Entry {
    schema_version: u32,
    action: Action,
    adapter: LoraAdapterRef,
    /// The `AdapterPromotion` receipt that proved the adapter.
    receipt: ContentHash,
}

/// Files and history of all adapters of a project.
#[derive(Debug, Clone)]
pub struct AdapterStore {
    project: PathBuf,
}

impl AdapterStore {
    #[must_use]
    pub fn new(project: PathBuf) -> Self {
        Self { project }
    }

    fn folder(&self) -> PathBuf {
        self.project.join("adapters")
    }

    /// Reads the file an adapter names and checks path, size, hash, header and rank.
    pub fn verify(&self, adapter: &LoraAdapterRef) -> Result<Vec<u8>, SwarmError> {
        if !is_plain(&adapter.path) {
            return Err(bad(
                "the adapter path must be relative, without `.` or `..`",
            ));
        }
        let root = self.project.canonicalize().map_err(io("open directory"))?;
        let mut path = root.join(&adapter.path);
        if path.is_dir() {
            path.push("adapters.safetensors");
        }
        let path = path.canonicalize().map_err(io("open adapter"))?;
        if !path.starts_with(&root) {
            return Err(bad("the adapter path leads out of its directory"));
        }
        let bytes = fs::read(&path).map_err(io("read adapter"))?;
        if bytes.len() as u64 != adapter.size_bytes || adapter_hash(&bytes) != adapter.adapter_hash
        {
            return Err(bad("the adapter file does not match its checksum"));
        }
        check_header(&bytes, adapter.rank)?;
        Ok(bytes)
    }

    /// Copies a worker's adapter from its checkpoint into the store, after every check. The result
    /// has the version `version`.
    pub fn import(
        &self,
        adapter: &LoraAdapterRef,
        version: u64,
    ) -> Result<LoraAdapterRef, SwarmError> {
        let bytes = self.verify(adapter)?;
        let source = self.project.join(&adapter.path);
        let source = if source.is_dir() {
            source.join("adapters.safetensors")
        } else {
            source
        };
        let name = source
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| bad("the adapter file has no name"))?;
        let target = self.folder().join(adapter.adapter_hash.to_string());
        // Servers read rank and target modules from the file next to the weights. It goes first:
        // whoever sees the weights sees a complete directory.
        let settings = source.with_file_name("adapter_config.json");
        if settings.is_file() {
            let settings = fs::read(&settings).map_err(io("read adapter settings"))?;
            write_atomic(&target.join("adapter_config.json"), &settings)?;
        }
        write_atomic(&target.join(name), &bytes)?;
        Ok(LoraAdapterRef {
            version,
            path: format!("adapters/{}/{name}", adapter.adapter_hash),
            ..adapter.clone()
        })
    }

    /// Deletes one imported adapter that no checkpoint needs any more. An adapter that was ever
    /// promoted stays, because a rollback may need it.
    pub(crate) fn discard(&self, adapter: ContentHash) -> Result<(), SwarmError> {
        if self
            .log()?
            .iter()
            .any(|e| e.adapter.adapter_hash == adapter)
        {
            return Ok(());
        }
        match fs::remove_dir_all(self.folder().join(adapter.to_string())) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                Err(io("remove adapter")(error))
            }
            _ => Ok(()),
        }
    }

    /// The training databases of an adapter and of all its parents, or `None` if it was never
    /// recorded (`11b`, P2-M10).
    pub(crate) fn ancestry(
        &self,
        adapter: ContentHash,
    ) -> Result<Option<BTreeSet<ContentHash>>, SwarmError> {
        let path = self.folder().join(adapter.to_string()).join(ANCESTRY);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(io("read adapter ancestry")(error)),
        };
        let ancestry: Ancestry =
            serde_json::from_slice(&bytes).map_err(|e| SwarmError::from(StoreError::Corrupt(e)))?;
        if ancestry.schema_version != 1 || ancestry.adapter != adapter {
            return Err(bad("the ancestry file belongs to another adapter"));
        }
        Ok(Some(ancestry.databases.into_iter().collect()))
    }

    /// Records what `adapter` was trained on, its parents included. Written before the adapter
    /// is offered for promotion, so a promoted adapter always has one.
    pub(crate) fn record_ancestry(
        &self,
        adapter: ContentHash,
        databases: &BTreeSet<ContentHash>,
    ) -> Result<(), SwarmError> {
        let body = Ancestry {
            schema_version: 1,
            adapter,
            databases: databases.iter().copied().collect(),
        };
        let bytes = serde_json::to_vec_pretty(&body).map_err(StoreError::Corrupt)?;
        let path = self.folder().join(adapter.to_string()).join(ANCESTRY);
        write_atomic(&path, &bytes)
    }

    fn log(&self) -> Result<Vec<Entry>, SwarmError> {
        let text = match fs::read_to_string(self.folder().join(LOG)) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]),
            Err(error) => return Err(io("read the promotion history")(error)),
        };
        text.lines()
            .map(|line| serde_json::from_str(line).map_err(|e| StoreError::Corrupt(e).into()))
            .collect()
    }

    fn append(&self, entry: Entry) -> Result<(), SwarmError> {
        let mut log = self.log()?;
        log.push(entry);
        let mut out = vec![];
        for entry in &log {
            serde_json::to_writer(&mut out, entry).map_err(StoreError::Corrupt)?;
            out.push(b'\n');
        }
        write_atomic(&self.folder().join(LOG), &out)
    }

    /// Adapters of `base_model` that led to the present state, oldest first. A rollback removes
    /// what came after its target.
    fn stack(&self, base_model: &str) -> Result<Vec<Entry>, SwarmError> {
        let mut stack: Vec<Entry> = vec![];
        for entry in self
            .log()?
            .into_iter()
            .filter(|e| e.adapter.base_model == base_model)
        {
            if entry.action == Action::Rollback
                && let Some(at) = stack
                    .iter()
                    .rposition(|e| e.adapter.adapter_hash == entry.adapter.adapter_hash)
            {
                stack.truncate(at + 1);
            } else {
                stack.push(entry);
            }
        }
        Ok(stack)
    }
}

/// Activates an adapter that beat the active one. The history is written first: if the process
/// dies in between, `active_adapter` still tells which entry is the real one.
pub async fn promote(
    store: &AdapterStore,
    project: &dyn ProjectStore,
    adapter: &LoraAdapterRef,
    receipt: ContentHash,
) -> Result<(), SwarmError> {
    let (files, entry) = (
        store.clone(),
        Entry {
            schema_version: 1,
            action: Action::Promote,
            adapter: adapter.clone(),
            receipt,
        },
    );
    blocking(move || {
        files.verify(&entry.adapter)?;
        files.append(entry)
    })
    .await?;
    Ok(project
        .promote_adapter(adapter.adapter_hash, receipt)
        .await?)
}

/// `train --rollback`: reactivates the adapter that was active before the current one, or the
/// earlier one named by `to`. Its file is checked first, so a damaged adapter is never activated.
///
/// The switch itself is one transaction of [`ProjectStore::promote_adapter`], with the receipt
/// that first promoted the adapter.
pub async fn rollback(
    store: &AdapterStore,
    project: &dyn ProjectStore,
    base_model: &str,
    to: Option<ContentHash>,
) -> Result<LoraAdapterRef, SwarmError> {
    let active = project
        .active_adapter(base_model)
        .await?
        .map(|a| a.adapter_hash);
    let (files, model) = (store.clone(), base_model.to_owned());
    let target = blocking(move || {
        let stack = files.stack(&model)?;
        let current = stack
            .iter()
            .rposition(|e| Some(e.adapter.adapter_hash) == active);
        let target = match to {
            Some(hash) => stack
                .iter()
                .rposition(|e| e.adapter.adapter_hash == hash)
                .filter(|_| Some(hash) != active),
            // An active adapter that is not on the stack was being rolled back when the process
            // ended: the top is where that rollback was going.
            None => match current {
                Some(at) => at.checked_sub(1),
                None => stack.len().checked_sub(1),
            },
        };
        let mut entry = target
            .and_then(|at| stack.into_iter().nth(at))
            .ok_or_else(|| StoreError::NotFound {
                entity: "an earlier adapter".to_owned(),
            })?;
        files.verify(&entry.adapter)?;
        entry.action = Action::Rollback;
        files.append(entry.clone())?;
        Ok(entry)
    })
    .await?;
    project
        .promote_adapter(target.adapter.adapter_hash, target.receipt)
        .await?;
    Ok(target.adapter)
}

#[cfg(test)]
pub(crate) mod tests {
    use safetensors::{Dtype, tensor::TensorView};

    use super::*;
    use crate::testing::MemoryProject;

    /// A tiny valid LoRA file. `seed` changes its bytes.
    pub(crate) fn lora_file(seed: u8, rank: usize, name: &str) -> Vec<u8> {
        let data = vec![seed; 4 * rank * 2];
        let view = TensorView::new(Dtype::F32, vec![2, rank], &data).unwrap();
        safetensors::serialize([(name, view)], None).unwrap()
    }

    pub(crate) fn write(project: &Path, seed: u8) -> LoraAdapterRef {
        let bytes = lora_file(seed, 4, "layers.0.q_proj.lora_a");
        let path = format!("runs/r/checkpoints/step-{seed}/adapters.safetensors");
        fs::create_dir_all(project.join(&path).parent().unwrap()).unwrap();
        fs::write(project.join(&path), &bytes).unwrap();
        fs::write(
            project.join(&path).with_file_name("adapter_config.json"),
            b"{}",
        )
        .unwrap();
        LoraAdapterRef {
            schema_version: 1,
            adapter_hash: adapter_hash(&bytes),
            version: 1,
            base_model: "qwen3-4b".into(),
            base_weights_hash: ContentHash::of_parts("test", &[]),
            rank: 4,
            target_modules: vec!["q_proj".into()],
            size_bytes: bytes.len() as u64,
            path,
        }
    }

    #[test]
    fn hash_follows_the_inference_contract() {
        assert_eq!(
            adapter_hash(b"x"),
            ContentHash::of_parts("localrsi.adapter.v1", &[b"x"])
        );
    }

    #[test]
    fn import_checks_everything_and_is_idempotent() {
        let home = tempfile::tempdir().unwrap();
        let run = home.path();
        let store = AdapterStore::new(home.path().to_owned());
        let source = write(run, 1);
        let adapter = store.import(&source, 7).unwrap();
        assert_eq!(
            (adapter.version, store.import(&source, 7).unwrap()),
            (7, adapter.clone())
        );
        assert!(store.verify(&adapter).is_ok());
        assert!(
            home.path()
                .join("adapters")
                .join(adapter.adapter_hash.to_string())
                .join("adapter_config.json")
                .exists()
        );

        for broken in [
            LoraAdapterRef {
                path: "../runs/r/x".into(),
                ..source.clone()
            },
            LoraAdapterRef {
                path: "/etc/passwd".into(),
                ..source.clone()
            },
            LoraAdapterRef {
                rank: 8,
                ..source.clone()
            },
            LoraAdapterRef {
                size_bytes: 1,
                ..source.clone()
            },
            LoraAdapterRef {
                adapter_hash: ContentHash([0; 32]),
                ..source.clone()
            },
        ] {
            assert!(store.import(&broken, 1).is_err(), "{broken:?}");
        }
        let mut foreign = source.clone();
        let bytes = lora_file(1, 4, "layers.0.q_proj.weight");
        fs::write(run.join(&source.path), &bytes).unwrap();
        (foreign.adapter_hash, foreign.size_bytes) = (adapter_hash(&bytes), bytes.len() as u64);
        assert!(store.import(&foreign, 1).is_err());
    }

    #[tokio::test]
    async fn fr077_rollback_returns_to_any_earlier_adapter() {
        let home = tempfile::tempdir().unwrap();
        let run = home.path();
        let store = AdapterStore::new(home.path().to_owned());
        let project = MemoryProject::default();
        let receipt = |i: u8| ContentHash::of_parts("receipt", &[&[i]]);
        let mut all = vec![];
        assert!(rollback(&store, &project, "qwen3-4b", None).await.is_err());
        for i in 1..=4 {
            let adapter = store.import(&write(run, i), u64::from(i)).unwrap();
            project.known(&adapter);
            promote(&store, &project, &adapter, receipt(i))
                .await
                .unwrap();
            all.push(adapter);
        }
        let active = || project.active_adapter("qwen3-4b");
        assert_eq!(
            rollback(&store, &project, "qwen3-4b", None).await.unwrap(),
            all[2]
        );
        assert_eq!(active().await.unwrap().as_ref(), Some(&all[2]));
        assert_eq!(
            rollback(&store, &project, "qwen3-4b", None).await.unwrap(),
            all[1]
        );
        assert_eq!(project.last_receipt(), Some(receipt(2)));
        // Forward again, then straight back to the first one.
        promote(&store, &project, &all[3], receipt(4))
            .await
            .unwrap();
        let first = Some(all[0].adapter_hash);
        assert_eq!(
            rollback(&store, &project, "qwen3-4b", first).await.unwrap(),
            all[0]
        );
        assert!(rollback(&store, &project, "qwen3-4b", None).await.is_err());
        assert_eq!(active().await.unwrap().as_ref(), Some(&all[0]));
        // Other models have their own history.
        assert!(rollback(&store, &project, "qwen3-8b", None).await.is_err());
    }

    #[tokio::test]
    async fn a_damaged_adapter_is_never_activated_and_crashes_are_resolved() {
        let home = tempfile::tempdir().unwrap();
        let run = home.path();
        let store = AdapterStore::new(home.path().to_owned());
        let project = MemoryProject::default();
        let receipt = ContentHash::of_parts("receipt", &[]);
        let a = store.import(&write(run, 1), 1).unwrap();
        let b = store.import(&write(run, 2), 2).unwrap();
        project.known(&a);
        project.known(&b);
        promote(&store, &project, &a, receipt).await.unwrap();
        promote(&store, &project, &b, receipt).await.unwrap();
        fs::write(home.path().join(&a.path), b"damaged").unwrap();
        assert!(rollback(&store, &project, "qwen3-4b", None).await.is_err());
        assert_eq!(
            project.active_adapter("qwen3-4b").await.unwrap(),
            Some(b.clone())
        );

        // The history says "rolled back", the store does not yet: a second attempt completes it.
        let a = store.import(&write(run, 1), 1).unwrap();
        let entry = Entry {
            schema_version: 1,
            action: Action::Rollback,
            adapter: a.clone(),
            receipt,
        };
        store.append(entry).unwrap();
        assert_eq!(
            rollback(&store, &project, "qwen3-4b", None).await.unwrap(),
            a
        );
        // Promoted adapters stay on disk.
        store.discard(b.adapter_hash).unwrap();
        assert!(store.verify(&b).is_ok());
    }
}
