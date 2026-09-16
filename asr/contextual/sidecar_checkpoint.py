"""Versioned checkpoint metadata for contextual sidecars."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class SidecarCheckpointMetadata:
    """Hashes required to reproduce or reject an incompatible sidecar."""

    architecture: str
    qwen_model: str
    qwen_hash: str
    glclap_hash: str
    index_hash: str
    calibrator_hash: str
    tokenizer_hash: str
    catalog_hash: str
    config: Mapping[str, Any]
    format_version: str = "context-bias-sidecar-v1"

    def validate(self, expected: Mapping[str, str]) -> None:
        """Fail closed when a supplied non-empty runtime hash differs."""
        values = asdict(self)
        mismatches = {
            key: (values.get(key), value)
            for key, value in expected.items()
            if value and values.get(key) != value
        }
        if mismatches:
            raise RuntimeError(f"sidecar dependency hash mismatch: {mismatches}")


def save_sidecar_checkpoint(path: str | Path, model: Any,
                            metadata: SidecarCheckpointMetadata,
                            optimizer: Any | None = None) -> None:
    """Write trainable weights plus complete dependency metadata."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError("saving sidecar checkpoints requires PyTorch") from exc
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": asdict(metadata), "model": model.state_dict()}
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, target)
    target.with_suffix(target.suffix + ".metadata.json").write_text(
        json.dumps(asdict(metadata), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_sidecar_checkpoint(path: str | Path, model: Any,
                            expected_hashes: Mapping[str, str] | None = None) -> SidecarCheckpointMetadata:
    """Validate metadata before loading a sidecar state dictionary."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError("loading sidecar checkpoints requires PyTorch") from exc
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    metadata = SidecarCheckpointMetadata(**payload["metadata"])
    metadata.validate(expected_hashes or {})
    model.load_state_dict(payload["model"], strict=True)
    return metadata
