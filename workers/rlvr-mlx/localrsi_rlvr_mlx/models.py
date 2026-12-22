"""Finds the weights of a base model."""

from __future__ import annotations

from pathlib import Path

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


def resolve(project: Path, name: str) -> Path:
    """`models/<name>` in the project, else the Hugging Face cache, else a download."""
    local = project / "models" / name
    if ".." not in Path(name).parts and (local / "config.json").is_file():
        return local
    repository, revision = PINNED.get(name, (name, None))
    if repository.count("/") != 1:
        raise WorkerError("trainer.unknown_model", "the base model is not in the catalog")
    from huggingface_hub import snapshot_download

    try:
        folder = snapshot_download(repository, revision=revision, allow_patterns=FILES)
    except Exception as error:
        raise WorkerError(
            "trainer.download", "the weights of the base model could not be fetched"
        ) from error
    return Path(folder)
