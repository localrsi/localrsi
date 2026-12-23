"""Finds the weights of a base model."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from .protocol import WorkerError

# Catalog names, with the builds pinned in `docs/sdlc/06-BENCHMARK-SPEC.md`, 1.4.
PINNED = {
    "qwen3-4b": (
        "mlx-community/Qwen3-4B-4bit",
        "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25",
    ),
    "qwen3-8b": (
        "mlx-community/Qwen3-8B-4bit",
        "545dc4251c05440727734bcd94334791f6ab0192",
    ),
    "mistral-small-24b": (
        "mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit",
        "2a1d5eabfc504747bdc24178394821a1efc0edde",
    ),
    "qwen3-30b-a3b": (
        "mlx-community/Qwen3-30B-A3B-4bit",
        "d388dead1515f5e085ef7a0431dd8fadf0886c57",
    ),
}
FILES = ["*.json", "*.safetensors"]
HEX = frozenset("0123456789abcdef")


def resolve(project: Path, name: str) -> Path:
    """`models/<name>` in the project, else a pinned build from the Hugging Face cache or hub.

    P2-L11: a name never leads out of `models/`, and a download is always one fixed commit.
    A repository outside the catalog names its own: `owner/repo@<40 hex digits>`.
    """
    parts = PurePosixPath(name).parts
    if not parts or PurePosixPath(name).is_absolute() or ".." in parts or "\0" in name:
        raise WorkerError("trainer.unknown_model", "a model name is a relative path in `models/`")
    root = (project / "models").resolve()
    local = (root / name).resolve()
    if not local.is_relative_to(root):
        raise WorkerError("trainer.unknown_model", "the model folder is outside `models/`")
    if (local / "config.json").is_file():
        return local
    repository, _, revision = name.partition("@")
    if name in PINNED:
        repository, revision = PINNED[name]
    elif repository.count("/") != 1:
        raise WorkerError("trainer.unknown_model", "the base model is not in the catalog")
    elif len(revision) != 40 or not HEX.issuperset(revision):
        message = "a model outside the catalog needs a commit: `owner/repo@<40 hex digits>`"
        raise WorkerError("trainer.unpinned_model", message)
    from huggingface_hub import snapshot_download

    try:
        folder = snapshot_download(repository, revision=revision, allow_patterns=FILES)
    except Exception as error:
        raise WorkerError(
            "trainer.download", "the weights of the base model could not be fetched"
        ) from error
    return Path(folder)
