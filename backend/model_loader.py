import importlib
import logging
import os
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT_PATH = Path("ml_pipeline/checkpoints/world_model.pt")


def load_world_model(
    checkpoint_path: Optional[str | os.PathLike] = None,
    device: str = "cpu",
) -> Optional[dict[str, Any]]:
    """Load a WorldForge checkpoint safely, returning None if missing."""
    path = Path(checkpoint_path) if checkpoint_path else DEFAULT_CHECKPOINT_PATH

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
        logger.info("Loaded world model checkpoint from '%s' on '%s'.", path, device)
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
