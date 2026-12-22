//! LoRA adapters: checks before use, and which ones the server holds (FR-037).

use std::{
    collections::HashMap,
    path::{Component, Path, PathBuf},
    sync::{Arc, Mutex, PoisonError},
};

use localrsi_types::{id::ContentHash, inference::LoraAdapterRef};
use safetensors::SafeTensors;
use tokio::sync::Notify;

use crate::wire::Dialect;

/// Adapters of the models in the catalog are about 30 MB.
const FILE_MAX: u64 = 2 * 1024 * 1024 * 1024;
const LOADED_MAX: usize = 8;

/// `LoraAdapterRef::adapter_hash` of a safetensors file:
/// `of_parts("localrsi.adapter.v1", [file])`.
#[must_use]
pub fn adapter_hash(file: &[u8]) -> ContentHash {
    ContentHash::of_parts("localrsi.adapter.v1", &[file])
}

/// How requests name a loaded adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Handle {
    /// vLLM: replaces the model name.
    ModelName(String),
    /// SGLang: `base:name`.
    Suffix(String),
    LlamaId(u32),
    /// `mlx-lm`: directory with `adapters.safetensors`.
    Directory(String),
}

/// Unique per content and version, so a server can never serve another version under it.
pub(crate) fn served_name(adapter: &LoraAdapterRef) -> String {
    let hash = adapter.adapter_hash.to_string();
    format!("localrsi-{}-v{}", &hash[..16], adapter.version)
}

/// Checks path, size, hash and header, and returns the directory of the adapter. Reads the whole
/// file, so it belongs on a blocking thread.
pub(crate) fn verify(
    project_dir: &Path,
    adapter: &LoraAdapterRef,
    dialect: Dialect,
) -> Result<PathBuf, String> {
    let relative = Path::new(&adapter.path);
    let plain = |part: Component<'_>| matches!(part, Component::Normal(_));
    if adapter.path.is_empty() || !relative.components().all(plain) {
        return Err("the path must be relative, without `.` or `..`".to_owned());
    }
    // Error kinds only: the messages of the system hold absolute paths.
    let resolve = |path: &Path| {
        path.canonicalize()
            .map_err(|error| format!("the file cannot be opened: {}", error.kind()))
    };
    let root = resolve(project_dir)?;
    let inside = |path: PathBuf| {
        if path.starts_with(&root) {
            Ok(path)
        } else {
            Err("a link leads out of the project directory".to_owned())
        }
    };
    let mut file = inside(resolve(&root.join(relative))?)?;
    if file.is_dir() {
        let name = match dialect {
            Dialect::Vllm | Dialect::Sglang => "adapter_model.safetensors",
            _ => "adapters.safetensors",
        };
        file = inside(resolve(&file.join(name)).map_err(|error| format!("`{name}`: {error}"))?)?;
    }
    let size = file
        .metadata()
        .map_err(|error| error.kind().to_string())?
        .len();
    if size != adapter.size_bytes || size > FILE_MAX {
        return Err(format!(
            "the file has {size} bytes, expected {}",
            adapter.size_bytes
        ));
    }
    let bytes = std::fs::read(&file).map_err(|error| error.kind().to_string())?;
    if adapter_hash(&bytes) != adapter.adapter_hash {
        return Err("the checksum does not match".to_owned());
    }
    check_header(&bytes, adapter.rank)?;
    let directory = file.parent().ok_or("the file has no directory")?;
    Ok(directory.to_owned())
}

/// The file is well formed and holds LoRA matrices of the stated rank, and nothing that is not a
/// LoRA tensor, such as a replaced base weight.
fn check_header(bytes: &[u8], rank: u32) -> Result<(), String> {
    let (_, metadata) = SafeTensors::read_metadata(bytes)
        .map_err(|_| "the file is not valid safetensors".to_owned())?;
    let tensors = metadata.tensors();
    if tensors.is_empty() {
        return Err("the file has no tensor".to_owned());
    }
    for (name, info) in tensors {
        if !name.to_ascii_lowercase().contains("lora_") {
            return Err("the file has a tensor that is not LoRA".to_owned());
        }
        if info.shape.len() == 2 && !info.shape.contains(&(rank as usize)) {
            return Err(format!("the file has a matrix whose rank is not {rank}"));
        }
    }
    Ok(())
}

struct Entry {
    adapter: LoraAdapterRef,
    handle: Arc<Handle>,
    in_flight: u32,
    retiring: bool,
}

#[derive(Default)]
pub(crate) struct Registry {
    entries: Mutex<HashMap<ContentHash, Entry>>,
    released: Notify,
}

/// One loaded adapter, for display and for the staleness limits of ARC-62.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdapterStatus {
    pub hash: ContentHash,
    pub version: u64,
    pub in_flight: u32,
}

/// Keeps an adapter loaded while a request uses it.
pub(crate) struct AdapterLease {
    registry: Arc<Registry>,
    pub handle: Arc<Handle>,
    pub tag: (ContentHash, u64),
}

impl Registry {
    fn with<T>(&self, f: impl FnOnce(&mut HashMap<ContentHash, Entry>) -> T) -> T {
        f(&mut self.entries.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// `true` when it is loaded already. Takes back a pending unload.
    pub fn revive(&self, adapter: &LoraAdapterRef) -> Result<bool, String> {
        self.with(|entries| {
            let full = entries.len() >= LOADED_MAX;
            match entries.get_mut(&adapter.adapter_hash) {
                Some(entry) if entry.adapter == *adapter => {
                    entry.retiring = false;
                    Ok(true)
                }
                Some(_) => Err("it is loaded with another version or description".to_owned()),
                None if full => Err(format!(
                    "{LOADED_MAX} adapters are loaded; unload one first"
                )),
                None => Ok(false),
            }
        })
    }

    pub fn insert(&self, adapter: LoraAdapterRef, handle: Handle) {
        self.with(|entries| {
            entries
                .entry(adapter.adapter_hash)
                .or_insert(Entry {
                    adapter,
                    handle: Arc::new(handle),
                    in_flight: 0,
                    retiring: false,
                })
                .retiring = false;
        });
    }

    /// The request names hash **and** version. Both must match what was loaded, so a rollout is
    /// never tagged with a policy that did not write it.
    pub fn lease(self: &Arc<Self>, adapter: &LoraAdapterRef) -> Result<AdapterLease, String> {
        self.with(|entries| {
            let entry = entries
                .get_mut(&adapter.adapter_hash)
                .filter(|entry| !entry.retiring)
                .ok_or("it is not loaded")?;
            if entry.adapter.version != adapter.version {
                return Err(format!(
                    "version {} is loaded, the request names {}",
                    entry.adapter.version, adapter.version
                ));
            }
            entry.in_flight += 1;
            Ok(AdapterLease {
                registry: self.clone(),
                handle: entry.handle.clone(),
                tag: (adapter.adapter_hash, adapter.version),
            })
        })
    }

    /// Refuses new requests and waits for the ones in flight. `None` when it is not loaded, or
    /// was loaded again meanwhile.
    pub async fn retire(&self, hash: ContentHash) -> Option<(LoraAdapterRef, Arc<Handle>)> {
        self.with(|entries| {
            entries.get_mut(&hash)?.retiring = true;
            Some(())
        })?;
        loop {
            // Registered before the check, so a release in between is not missed.
            let released = self.released.notified();
            let idle = self.with(|entries| {
                let entry = entries.get(&hash).filter(|entry| entry.retiring)?;
                Some((entry.in_flight == 0).then(|| (entry.adapter.clone(), entry.handle.clone())))
            })?;
            if idle.is_some() {
                return idle;
            }
            released.await;
        }
    }

    /// After the server confirmed the unload.
    pub fn remove(&self, hash: ContentHash) {
        self.with(|entries| {
            if entries.get(&hash).is_some_and(|entry| entry.retiring) {
                entries.remove(&hash);
            }
        });
    }

    pub fn status(&self) -> Vec<AdapterStatus> {
        let mut all: Vec<_> = self.with(|entries| {
            entries
                .values()
                .map(|entry| AdapterStatus {
                    hash: entry.adapter.adapter_hash,
                    version: entry.adapter.version,
                    in_flight: entry.in_flight,
                })
                .collect()
        });
        all.sort_by_key(|status| (status.version, status.hash));
        all
    }
}

impl Drop for AdapterLease {
    fn drop(&mut self) {
        self.registry.with(|entries| {
            if let Some(entry) = entries.get_mut(&self.tag.0) {
                entry.in_flight = entry.in_flight.saturating_sub(1);
            }
        });
        self.registry.released.notify_waiters();
    }
}

/// A small valid adapter file for tests: one LoRA pair of the given rank.
#[cfg(test)]
pub(crate) fn sample_file(rank: usize) -> Vec<u8> {
    use safetensors::{Dtype, serialize, tensor::TensorView};
    let data = vec![0u8; 4 * 16 * rank];
    let view = |shape: Vec<usize>| TensorView::new(Dtype::F32, shape, &data).unwrap();
    serialize(
        [
            ("layers.0.q_proj.lora_a", view(vec![16, rank])),
            ("layers.0.q_proj.lora_b", view(vec![rank, 16])),
        ],
        None,
    )
    .unwrap()
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    fn reference(path: &str, bytes: &[u8]) -> LoraAdapterRef {
        LoraAdapterRef {
            schema_version: 1,
            adapter_hash: adapter_hash(bytes),
            version: 3,
            base_model: "m".to_owned(),
            base_weights_hash: ContentHash([0; 32]),
            rank: 8,
            target_modules: vec!["q_proj".to_owned()],
            size_bytes: bytes.len() as u64,
            path: path.to_owned(),
        }
    }

    #[test]
    fn a_good_adapter_passes_by_file_and_by_directory() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = sample_file(8);
        fs::create_dir(dir.path().join("a")).unwrap();
        fs::write(dir.path().join("a/adapters.safetensors"), &bytes).unwrap();
        for path in ["a", "a/adapters.safetensors"] {
            let found = verify(dir.path(), &reference(path, &bytes), Dialect::MlxLm).unwrap();
            assert!(found.is_absolute() && found.ends_with("a"));
        }
        let error = verify(dir.path(), &reference("a", &bytes), Dialect::Vllm).unwrap_err();
        assert!(error.contains("adapter_model.safetensors"), "{error}");
    }

    #[test]
    fn bad_adapters_are_refused_before_any_request() {
        let outer = tempfile::tempdir().unwrap();
        let project = outer.path().join("project");
        fs::create_dir(&project).unwrap();
        let good = sample_file(8);
        fs::write(outer.path().join("secret.safetensors"), &good).unwrap();
        fs::write(project.join("good.safetensors"), &good).unwrap();
        fs::write(project.join("junk.safetensors"), b"junk").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(outer.path(), project.join("link")).unwrap();

        let absolute = project.join("good.safetensors");
        for path in [
            "",
            "../secret.safetensors",
            "./good.safetensors",
            absolute.to_str().unwrap(),
            "link/secret.safetensors",
            "missing.safetensors",
        ] {
            let error = verify(&project, &reference(path, &good), Dialect::MlxLm).unwrap_err();
            assert!(!error.contains(outer.path().to_str().unwrap()), "{error}");
        }
        let check = |change: fn(&mut LoraAdapterRef)| {
            let mut adapter = reference("good.safetensors", &good);
            change(&mut adapter);
            verify(&project, &adapter, Dialect::MlxLm).unwrap_err()
        };
        assert!(check(|a| a.size_bytes += 1).contains("bytes"));
        assert!(check(|a| a.adapter_hash.0[0] ^= 1).contains("checksum"));
        assert!(check(|a| a.rank = 4).contains("rank"));
        let junk = reference("junk.safetensors", b"junk");
        assert!(verify(&project, &junk, Dialect::MlxLm).is_err());
    }

    #[test]
    fn a_file_with_base_weights_is_not_an_adapter() {
        use safetensors::{Dtype, serialize, tensor::TensorView};
        let data = [0u8; 4 * 64];
        let view = TensorView::new(Dtype::F32, vec![8, 8], &data).unwrap();
        let bytes = serialize([("model.embed_tokens.weight", view)], None).unwrap();
        assert!(check_header(&bytes, 8).unwrap_err().contains("not LoRA"));
    }

    #[tokio::test]
    async fn fr_037_unload_waits_for_requests_and_versions_are_pinned() {
        let registry = Arc::new(Registry::default());
        let adapter = reference("a", b"x");
        assert!(registry.lease(&adapter).is_err(), "not loaded");
        assert!(!registry.revive(&adapter).unwrap());
        registry.insert(adapter.clone(), Handle::LlamaId(0));
        assert!(registry.revive(&adapter).unwrap());
        let mut newer = adapter.clone();
        newer.version = 4;
        assert!(
            registry
                .lease(&newer)
                .is_err_and(|error| error.contains("version 3"))
        );

        let lease = registry.lease(&adapter).unwrap();
        let retired = tokio::spawn({
            let registry = registry.clone();
            async move { registry.retire(adapter_hash(b"x")).await }
        });
        while registry.lease(&adapter).is_ok() {
            tokio::task::yield_now().await;
        }
        tokio::task::yield_now().await;
        assert!(!retired.is_finished());
        assert_eq!(registry.status()[0].in_flight, 1);
        drop(lease);
        assert!(retired.await.unwrap().is_some());
        registry.remove(adapter.adapter_hash);
        assert!(registry.status().is_empty());
        assert!(registry.retire(adapter.adapter_hash).await.is_none());
    }
}
