import asyncio
import time
from typing import Any

from aiortc import VideoStreamTrack
from av import VideoFrame
import cv2
import numpy as np


class WorldTrack(VideoStreamTrack):
    """Base video track with snapshot and reset support."""

    kind = "video"

    def __init__(self, width: int = 1280, height: int = 720, fps: int = 30) -> None:
        super().__init__()
        self.width = width
        self.height = height
        self.fps = fps
        self._pts = 0
        self.frame_count = 0
        self.last_action: str | None = None
        self.last_action_ms: float | None = None
        self.x = 0
        self.y = 0

    def get_snapshot(self) -> dict[str, Any]:
        """Return a debugging snapshot of current position, last action, and frame count."""
        return {
            "position": {"x": self.x, "y": self.y},
            "last_action": self.last_action,
            "last_action_ms": self.last_action_ms,
            "frame_count": self.frame_count,
        }

    def get_stats_snapshot(self) -> dict[str, Any]:
        """Return a /stats-friendly snapshot payload for Mid-Review debugging."""
        return {
            "track": self.__class__.__name__,
            "dimensions": {"width": self.width, "height": self.height, "fps": self.fps},
            "snapshot": self.get_snapshot(),
        }

    async def reset(self) -> None:
        self._pts = 0
        self.frame_count = 0
        self.x = 0
        self.y = 0
        self.last_action = "RESET"
        self.last_action_ms = time.perf_counter() * 1000.0

    async def recv(self) -> VideoFrame:
        await asyncio.sleep(1 / self.fps)
        frame_bgr = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame = VideoFrame.from_ndarray(frame_bgr, format="bgr24")
        self._pts += int(90000 / self.fps)
        self.frame_count += 1
        frame.pts = self._pts
        frame.time_base = "1/90000"
        return frame


class PlayerWorldTrack(WorldTrack):
    """Subclass of WorldTrack that moves a white square on W/A/S/D and RESET actions."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        square_size: int = 60,
        step: int = 24,
        **kwargs: Any,
    ) -> None:
        super().__init__(width=width, height=height, **kwargs)
        self.square_size = square_size
        self.step = step
        self._lock = asyncio.Lock()

        # Start centered in the frame
        self.x, self.y = self._center_coords()

    def _center_coords(self) -> tuple[int, int]:
        return (
            max(0, (self.width - self.square_size) // 2),
            max(0, (self.height - self.square_size) // 2),
        )

    def get_snapshot(self) -> dict[str, Any]:
        """Return state snapshot for PlayerWorldTrack including square dimensions and timing."""
        max_x = max(0, self.width - self.square_size)
        max_y = max(0, self.height - self.square_size)
        return {
            "position": {"x": self.x, "y": self.y},
            "last_action": self.last_action,
            "last_action_ms": self.last_action_ms,
            "frame_count": self.frame_count,
            "square_size": self.square_size,
            "step": self.step,
            "bounds": {"max_x": max_x, "max_y": max_y},
        }

    def get_stats_snapshot(self) -> dict[str, Any]:
        """Expose PlayerWorldTrack snapshot under /stats debugging structure."""
        base = super().get_stats_snapshot()
        base["player"] = {
            "square_size": self.square_size,
            "step": self.step,
        }
        return base

    def get_capture_metadata(self) -> dict[str, Any]:
        """Lightweight metadata hook for side-by-side frame capture and latency checks."""
        return {
            "frame_count": self.frame_count,
            "position": {"x": self.x, "y": self.y},
            "last_action": self.last_action,
            "last_action_ms": self.last_action_ms,
        }

    async def handle_action(
        self, action: str, pressed: bool | None = True
    ) -> tuple[int, int]:
        """Update white square position for W/A/S/D or RESET actions in O(1)."""
        if pressed is False:
            return self.x, self.y

        key = (action or "").strip().upper()
        if key == "RESET":
            return await self.reset()

        dx, dy = 0, 0
        if key == "W":
            dy = -self.step
        elif key == "S":
            dy = self.step
        elif key == "A":
            dx = -self.step
        elif key == "D":
            dx = self.step
        else:
            return self.x, self.y

        async with self._lock:
            max_x = max(0, self.width - self.square_size)
            max_y = max(0, self.height - self.square_size)
            self.x = min(max(0, self.x + dx), max_x)
            self.y = min(max(0, self.y + dy), max_y)
            self.last_action = key
            self.last_action_ms = time.perf_counter() * 1000.0
            return self.x, self.y

    async def reset(self) -> tuple[int, int]:
        """Reset tracking state and recenter the square safely."""
        async with self._lock:
            self._pts = 0
            self.frame_count = 0
            self.last_action = "RESET"
            self.last_action_ms = time.perf_counter() * 1000.0
            self.x, self.y = self._center_coords()
            return self.x, self.y

    async def recv(self) -> VideoFrame:
        frame = await super().recv()
        img = frame.to_ndarray(format="bgr24")

        async with self._lock:
            h, w = img.shape[:2]
            self.height, self.width = h, w
            max_x = max(0, self.width - self.square_size)
            max_y = max(0, self.height - self.square_size)
            self.x = min(max(0, self.x), max_x)
            self.y = min(max(0, self.y), max_y)
            self.frame_count += 1

            x1, y1 = int(self.x), int(self.y)
            x2, y2 = int(self.x + self.square_size), int(self.y + self.square_size)

            # Draw filled white square (BGR: 255, 255, 255)
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), thickness=-1)

        out_frame = VideoFrame.from_ndarray(img, format="bgr24")
        out_frame.pts = frame.pts
        out_frame.time_base = frame.time_base
        return out_frame