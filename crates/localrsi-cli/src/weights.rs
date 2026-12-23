//! Which weights a base model name means on this machine, and their hash (`11e`, M-4).
//!
//! No provider and no catalog row can know this: it depends on the files of the project. The
//! trainers in `workers/rlvr-mlx` and `workers/rlvr-cuda` load the same folder and hash it the
//! same way (`models.resolve`, `trainer.base_files`, `protocol.hash_files`), so an adapter that
//! they write names the hash that this module computed before the job started. A change here is a
//! change there.

use std::{
    ffi::OsString,
    io::Read,
    path::{Component, Path, PathBuf},
};

use localrsi_types::id::ContentHash;

use crate::{cli::Exit, exit::refuse};

const DOMAIN: &str = "localrsi.base_weights.v1";
const CHUNK: usize = 16 << 20;

/// Catalog name, repository and commit: `PINNED` of the worker for this platform.
type Pin = (&'static str, &'static str, &'static str);

const MLX: [Pin; 4] = [
    (
        "qwen3-4b",
        "mlx-community/Qwen3-4B-4bit",
        "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25",
    ),
    (
        "qwen3-8b",
        "mlx-community/Qwen3-8B-4bit",
        "545dc4251c05440727734bcd94334791f6ab0192",
    ),
    (
        "mistral-small-24b",
        "mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit",
        "2a1d5eabfc504747bdc24178394821a1efc0edde",
    ),
    (
        "qwen3-30b-a3b",
        "mlx-community/Qwen3-30B-A3B-4bit",
        "d388dead1515f5e085ef7a0431dd8fadf0886c57",
    ),
];

const CUDA: [Pin; 4] = [
    (
        "qwen3-4b",
        "Qwen/Qwen3-4B",
        "1cfa9a7208912126459214e8b04321603b3df60c",
    ),
    (
        "qwen3-8b",
        "Qwen/Qwen3-8B",
        "b968826d9c46dd6066d109eabc6255188de91218",
    ),
    (
        "mistral-small-24b",
        "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
        "95a6d26c4bfb886c58daf9d3f7332c857cb27b43",
    ),
    (
        "qwen3-30b-a3b",
        "Qwen/Qwen3-30B-A3B",
        "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39",
    ),
];

/// The hash of the weights of `name`, or `None` when they are not on this machine. Reads every
/// byte of them, so only a command that needs the hash asks for it.
pub async fn base_weights(project: &Path, name: &str) -> anyhow::Result<Option<ContentHash>> {
    let (project, name) = (project.to_owned(), name.to_owned());
    tokio::task::spawn_blocking(move || {
        let cache = hub_cache(|key| std::env::var_os(key));
        match folder(&project, &name, cache.as_deref())? {
            Some(folder) => hash(&folder).map(Some),
            None => Ok(None),
        }
    })
    .await?
}

/// What training calls the base of a job that needs no weights: Tier 0 rewrites prompts only. The
/// domain is another one, so no file can have this hash.
pub fn prompt_only(name: &str) -> ContentHash {
    ContentHash::of_parts("localrsi.no_base_weights.v1", &[name.as_bytes()])
}

/// The Hugging Face cache as a worker finds it, from the variables that a worker is given.
fn hub_cache(variable: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    let set = |key: &str| variable(key).filter(|value| !value.is_empty());
    if let Some(cache) = set("HF_HUB_CACHE") {
        return Some(cache.into());
    }
    let home = match set("HF_HOME") {
        Some(home) => PathBuf::from(home),
        None => Path::new(&set("HOME")?).join(".cache/huggingface"),
    };
    Some(home.join("hub"))
}

/// `models/<name>` in the project, else the pinned build of the catalog, or `owner/repo@<commit>`,
/// in the Hugging Face cache. Never a download.
fn folder(project: &Path, name: &str, cache: Option<&Path>) -> anyhow::Result<Option<PathBuf>> {
    let relative = Path::new(name)
        .components()
        .all(|part| matches!(part, Component::Normal(_) | Component::CurDir));
    if name.is_empty() || name.contains('\0') || !relative {
        return Err(refuse(
            Exit::Usage,
            "a model name is a relative path in `models/`",
        ));
    }
    let root = project.join("models");
    let local = root.join(name);
    if local.join("config.json").is_file() {
        // Both resolved, so that a link cannot lead out of `models/`.
        let (root, local) = (root.canonicalize()?, local.canonicalize()?);
        if !local.starts_with(&root) || local == root {
            return Err(refuse(
                Exit::Usage,
                "the model folder is outside `models/` of the project",
            ));
        }
        return Ok(Some(local));
    }
    let pins = if cfg!(target_os = "macos") { MLX } else { CUDA };
    let pinned = pins.iter().find(|pin| pin.0 == name);
    let (repository, commit) = match pinned {
        Some((_, repository, commit)) => (*repository, *commit),
        None => match name.split_once('@') {
            Some((repository, commit)) if is_repository(repository) && is_commit(commit) => {
                (repository, commit)
            }
            _ => return Ok(None),
        },
    };
    let Some(cache) = cache else { return Ok(None) };
    let snapshot = cache
        .join(format!("models--{}", repository.replace('/', "--")))
        .join("snapshots")
        .join(commit);
    Ok(snapshot.join("config.json").is_file().then_some(snapshot))
}

fn is_repository(name: &str) -> bool {
    name.split('/').filter(|part| !part.is_empty()).count() == 2 && name.matches('/').count() == 1
}

fn is_commit(text: &str) -> bool {
    text.len() == 40
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// The config and weight files of a base folder, sorted by name.
fn base_files(folder: &Path) -> anyhow::Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(folder)? {
        let entry = entry?;
        let path = entry.path();
        let wanted = path
            .extension()
            .is_some_and(|kind| kind == "json" || kind == "safetensors");
        // Files of the cache are links, so the target decides.
        if !wanted || !path.is_file() {
            continue;
        }
        let Ok(name) = entry.file_name().into_string() else {
            return Err(refuse(
                Exit::Preflight,
                "a file of the base model has a name that is not Unicode",
            ));
        };
        if !name.starts_with('.') {
            names.push(name);
        }
    }
    names.sort_unstable();
    if !names.iter().any(|name| name.ends_with(".safetensors")) {
        return Err(incomplete("it holds no safetensors file"));
    }
    // A download that stopped half way has the index and not all of its files.
    let index = folder.join("model.safetensors.index.json");
    if index.is_file() {
        let index: serde_json::Value = serde_json::from_slice(&std::fs::read(index)?)
            .map_err(|_| incomplete("its index is not JSON"))?;
        let mut files = index["weight_map"].as_object().into_iter().flatten();
        if files.any(|(_, file)| {
            file.as_str()
                .is_none_or(|file| !names.iter().any(|name| name == file))
        }) {
            return Err(incomplete("files that its index names are missing"));
        }
    }
    Ok(names)
}

fn incomplete(reason: &str) -> anyhow::Error {
    refuse(
        Exit::Preflight,
        format!("the folder of the base model is incomplete: {reason}"),
    )
}

/// [`ContentHash::of_parts`] over name and content of every file in turn, without holding a file
/// in memory.
fn hash(folder: &Path) -> anyhow::Result<ContentHash> {
    let mut hasher = blake3::Hasher::new();
    let mut part = |bytes: &[u8]| {
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    };
    part(DOMAIN.as_bytes());
    let mut chunk = vec![0; CHUNK];
    for name in base_files(folder)? {
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        let mut file = std::fs::File::open(folder.join(&name))?;
        let mut left = file.metadata()?.len();
        hasher.update(&left.to_le_bytes());
        loop {
            let read = file.read(&mut chunk)?;
            // The length is hashed before the content, so both must be those of one version.
            if read == 0 && left == 0 {
                break;
            }
            left = match left.checked_sub(read as u64) {
                Some(rest) if read > 0 => rest,
                _ => {
                    return Err(refuse(
                        Exit::Failure,
                        format!("`{name}` of the base model changed while it was read"),
                    ));
                }
            };
            hasher.update(&chunk[..read]);
        }
    }
    Ok(ContentHash(*hasher.finalize().as_bytes()))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The base folder of the tests of both workers, and its hash as the workers compute it:
    ///
    /// ```text
    /// python3 -c "from localrsi_rlvr_mlx.trainer import *; print(hash_files(BASE_DOMAIN, folder,
    /// base_files(folder)))"
    /// ```
    pub const FIXTURE_HASH: &str =
        "12d56e7a2d3459b1ebd644170b0ea1d06896aafc5d9749a0b66751433444fee7";

    pub fn write_fixture(folder: &Path) {
        std::fs::create_dir_all(folder).unwrap();
        std::fs::write(folder.join("config.json"), br#"{"model_type": "qwen3"}"#).unwrap();
        std::fs::write(folder.join("model.safetensors"), b"weights ".repeat(1000)).unwrap();
    }

    /// M-4: the same folder has the same hash here and in the Python workers.
    #[test]
    fn m4_the_weights_hash_is_that_of_the_python_workers() {
        let project = tempfile::tempdir().unwrap();
        let folder = project.path().join("models/qwen3-4b");
        write_fixture(&folder);
        // Neither of these is a config or weight file of the folder.
        std::fs::write(folder.join("README.md"), b"text").unwrap();
        std::fs::write(folder.join(".hidden.json"), b"{}").unwrap();
        std::fs::create_dir(folder.join("sub.json")).unwrap();
        let found = hash(&folder).unwrap();
        assert_eq!(found.to_string(), FIXTURE_HASH);
        let parts: [&[u8]; 4] = [
            b"config.json",
            br#"{"model_type": "qwen3"}"#,
            b"model.safetensors",
            &b"weights ".repeat(1000),
        ];
        assert_eq!(found, ContentHash::of_parts(DOMAIN, &parts));
        // One changed byte is another base.
        std::fs::write(folder.join("model.safetensors"), b"weights!".repeat(1000)).unwrap();
        assert_ne!(hash(&folder).unwrap(), found);
    }

    /// The pins are those of the worker that will load the base.
    #[test]
    fn m4_the_pinned_builds_are_those_of_the_workers() {
        let workers = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workers");
        for (file, pins) in [
            ("rlvr-mlx/localrsi_rlvr_mlx/models.py", MLX),
            ("rlvr-cuda/localrsi_rlvr_cuda/models.py", CUDA),
        ] {
            let source = std::fs::read_to_string(workers.join(file)).unwrap();
            let table = source.split("PINNED = {").nth(1).unwrap();
            let table = table.split("\n}").next().unwrap();
            let quoted: Vec<&str> = table.split('"').skip(1).step_by(2).collect();
            let ours: Vec<&str> = pins.iter().flat_map(|pin| [pin.0, pin.1, pin.2]).collect();
            assert_eq!(quoted, ours, "{file}");
        }
    }

    /// `models/<name>` comes first, then the cache of the pinned commit; nothing else is a base.
    #[test]
    fn m4_the_base_folder_is_the_one_a_worker_finds() {
        let project = tempfile::tempdir().unwrap();
        let cache = project.path().join("cache");
        let find = |name: &str| folder(project.path(), name, Some(&cache));
        assert_eq!(find("qwen3-4b").unwrap(), None);
        assert_eq!(find("unknown").unwrap(), None);
        assert_eq!(find("owner/repo").unwrap(), None);
        for name in ["", "..", "../models/x", "/etc", "a/../../b", "a\0b"] {
            assert!(find(name).is_err(), "{name:?}");
        }

        let pins = if cfg!(target_os = "macos") { MLX } else { CUDA };
        let repository = pins[0].1.replace('/', "--");
        let snapshot = cache.join(format!("models--{repository}/snapshots/{}", pins[0].2));
        write_fixture(&snapshot);
        assert_eq!(find("qwen3-4b").unwrap(), Some(snapshot));
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let named = cache.join(format!("models--owner--repo/snapshots/{commit}"));
        write_fixture(&named);
        assert_eq!(find(&format!("owner/repo@{commit}")).unwrap(), Some(named));
        assert_eq!(find("owner/repo@main").unwrap(), None);

        let local = project.path().join("models/qwen3-4b");
        write_fixture(&local);
        assert_eq!(
            find("qwen3-4b").unwrap(),
            Some(local.canonicalize().unwrap())
        );
    }

    #[cfg(unix)]
    #[test]
    fn m4_a_link_out_of_the_models_folder_is_refused() {
        let project = tempfile::tempdir().unwrap();
        let outside = project.path().join("elsewhere");
        write_fixture(&outside);
        std::fs::create_dir(project.path().join("models")).unwrap();
        std::os::unix::fs::symlink(&outside, project.path().join("models/x")).unwrap();
        assert!(folder(project.path(), "x", None).is_err());
    }

    #[test]
    fn m4_an_incomplete_folder_has_no_hash() {
        let project = tempfile::tempdir().unwrap();
        let folder = project.path().join("x");
        write_fixture(&folder);
        let index = folder.join("model.safetensors.index.json");
        std::fs::write(&index, br#"{"weight_map": {"a": "model.safetensors"}}"#).unwrap();
        hash(&folder).unwrap();
        std::fs::write(
            &index,
            br#"{"weight_map": {"a": "model-00002.safetensors"}}"#,
        )
        .unwrap();
        assert!(hash(&folder).unwrap_err().to_string().contains("missing"));
        std::fs::remove_file(&index).unwrap();
        std::fs::remove_file(folder.join("model.safetensors")).unwrap();
        assert!(hash(&folder).is_err());
    }

    #[test]
    fn m4_the_hub_cache_follows_the_variables_of_a_worker() {
        let with = |set: &'static [(&str, &str)]| {
            hub_cache(|key| {
                let found = set.iter().find(|(name, _)| *name == key);
                found.map(|(_, value)| OsString::from(value))
            })
        };
        assert_eq!(with(&[]), None);
        assert_eq!(
            with(&[("HOME", "/h")]),
            Some("/h/.cache/huggingface/hub".into())
        );
        assert_eq!(
            with(&[("HOME", "/h"), ("HF_HOME", "/f")]),
            Some("/f/hub".into())
        );
        assert_eq!(
            with(&[("HF_HOME", "/f"), ("HF_HUB_CACHE", "/c")]),
            Some("/c".into())
        );
    }
}
