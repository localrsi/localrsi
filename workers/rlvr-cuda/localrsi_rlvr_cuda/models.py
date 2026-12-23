"""Finds the weights of a base model."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from .protocol import WorkerError

# Catalog names, with the revisions pinned in `docs/sdlc/06-BENCHMARK-SPEC.md`, 1.4. They are
# quantized to 4 bits while loading.
PINNED = {
    "qwen3-4b": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    "qwen3-8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "mistral-small-24b": (
        "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
        "95a6d26c4bfb886c58daf9d3f7332c857cb27b43",
    ),
    "qwen3-30b-a3b": (
        "Qwen/Qwen3-30B-A3B",
        "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39",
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
