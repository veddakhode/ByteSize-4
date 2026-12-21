import os
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class VideoSettings:
    fps: int = 30
    width: int = 1280
    height: int = 720


def load_video_settings(
    environ: Mapping[str, str] | None = None,
) -> VideoSettings:
    """Load and validate video settings from environment variables."""

    env = os.environ if environ is None else environ

    try:
        fps = int(env.get("WORLDFORGE_FPS", "30"))
        width = int(env.get("WORLDFORGE_WIDTH", "1280"))
        height = int(env.get("WORLDFORGE_HEIGHT", "720"))
    except ValueError as exc:
        raise ValueError(
            "WORLDFORGE_FPS, WORLDFORGE_WIDTH and "
            "WORLDFORGE_HEIGHT must be integers"
        ) from exc

    if fps <= 0:
        raise ValueError("WORLDFORGE_FPS must be greater than zero")

    if width <= 0:
        raise ValueError("WORLDFORGE_WIDTH must be greater than zero")

    if height <= 0:
        raise ValueError("WORLDFORGE_HEIGHT must be greater than zero")

    return VideoSettings(
        fps=fps,
        width=width,
        height=height,
    )