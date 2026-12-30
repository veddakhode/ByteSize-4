from __future__ import annotations

from dataclasses import dataclass
import importlib
import logging
import os
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT_PATH = Path("ml_pipeline/checkpoints/world_model.pt")
DISTILLED_CANDIDATE_PATHS: tuple[Path, ...] = (
    Path("ml_pipeline/checkpoints/world_model_distilled_fp16.pt"),
    Path("ml_pipeline/checkpoints/world_model_quantized.pt"),
    Path("ml_pipeline/checkpoints/world_model_distilled.pt"),
    DEFAULT_CHECKPOINT_PATH,
)


@dataclass
class LoadedWorldModel:
    """Lightweight wrapper around a loaded checkpoint for NeuralWorldTrack."""

    checkpoint: Any
    path: Path
    device: str = "cpu"
    status: str = "loaded"
    expects_rgb24: bool = False

    def predict(self, latents: Any, actions: Any = None) -> Any:
        if isinstance(self.checkpoint, dict):
            model = self.checkpoint.get("model")
            if callable(model):
                return model(latents, actions)
        if callable(self.checkpoint):
            return self.checkpoint(latents, actions)
        return None


def resolve_checkpoint_path(
    checkpoint_path: Optional[str | os.PathLike[str]] = None,
    prefer_distilled: bool = True,
) -> Optional[Path]:
    """Resolve an explicit checkpoint path or the best available ml_pipeline export."""
    if checkpoint_path is not None:
        return Path(checkpoint_path)

    candidates = DISTILLED_CANDIDATE_PATHS if prefer_distilled else (DEFAULT_CHECKPOINT_PATH,)
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return DEFAULT_CHECKPOINT_PATH


def load_world_model(
    checkpoint_path: Optional[str | os.PathLike[str]] = None,
    device: str = "cpu",
) -> Optional[dict[str, Any]]:
    """Load a WorldForge checkpoint safely, returning None if missing."""
    path = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_CHECKPOINT_PATH
    if not path.exists():
        logger.warning(
            "World model checkpoint not found at '%s'. Running in fallback mode.",
            path,
        )
        return None

    if not path.is_file():
        logger.warning(
            "Expected a checkpoint file at '%s', but found a non-file path.",
            path,
        )
        return None

    try:
        torch = importlib.import_module("torch")
        checkpoint = torch.load(path, map_location=device)
        logger.info(
            "Loaded world model checkpoint from '%s' on '%s'.",
            path,
            device,
        )
        return {
            "status": "loaded",
            "path": str(path),
            "device": device,
            "checkpoint": checkpoint,
        }
    except ImportError:
        logger.warning(
            "PyTorch is not installed; cannot load '%s'. Falling back to non-neural mode.",
            path,
        )
        return None
    except Exception as exc:
        logger.error("Failed to load checkpoint '%s': %s", path, exc)
        return None


def load_distilled_world_model(
    checkpoint_path: Optional[str | os.PathLike[str]] = None,
    device: str = "cpu",
    prefer_distilled: bool = True,
) -> Optional[LoadedWorldModel]:
    """Load distilled/checkpoint weights into a NeuralWorldTrack-compatible wrapper."""
    resolved = resolve_checkpoint_path(checkpoint_path, prefer_distilled=prefer_distilled)
    if resolved is None:
        return None

    loaded = load_world_model(resolved, device=device)
    if not loaded:
        return None

    checkpoint = loaded["checkpoint"]
    expects_rgb24 = bool(
        isinstance(checkpoint, dict) and checkpoint.get("expects_rgb24", False)
    )
    return LoadedWorldModel(
        checkpoint=checkpoint,
        path=Path(loaded["path"]),
        device=device,
        status=loaded["status"],
        expects_rgb24=expects_rgb24,
    )