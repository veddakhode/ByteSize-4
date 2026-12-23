import asyncio
import time
from fractions import Fraction
from typing import Any, Callable

import cv2
import numpy as np
from aiortc import VideoStreamTrack
from av import VideoFrame

from backend.config import load_video_settings


class WorldTrack(VideoStreamTrack):
    """Base video track with snapshot and reset support."""

    kind = "video"

    def __init__(
        self,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
    ) -> None:
        super().__init__()

        settings = load_video_settings()

        self.width = settings.width if width is None else width
        self.height = settings.height if height is None else height
        self.fps = settings.fps if fps is None else fps

        self._pts = 0
        self.frame_count = 0

        self.last_action: str | None = None
        self.last_action_ms: float | None = None

        self.action_to_frame_ms: float | None = None
        self._pending_action_ms: float | None = None

        self.x = 0
        self.y = 0

    def get_snapshot(self) -> dict[str, Any]:
        """Return current position, frame and latency information."""

        return {
            "position": {
                "x": self.x,
                "y": self.y,
            },
            "last_action": self.last_action,
            "last_action_ms": self.last_action_ms,
            "action_to_frame_ms": self.action_to_frame_ms,
            "frame_count": self.frame_count,
        }

    async def reset(self) -> None:
        """Reset frame, position and latency state."""

        self._pts = 0
        self.frame_count = 0

        self.x = 0
        self.y = 0

        self.last_action = "RESET"
        self.last_action_ms = time.perf_counter() * 1000.0

        self.action_to_frame_ms = None
        self._pending_action_ms = None

    async def recv(self) -> VideoFrame:
        """Generate a video frame using the configured settings."""

        await asyncio.sleep(1 / self.fps)

        frame_bgr = np.zeros(
            (self.height, self.width, 3),
            dtype=np.uint8,
        )

        frame = VideoFrame.from_ndarray(
            frame_bgr,
            format="bgr24",
        )

        self._pts += int(90000 / self.fps)
        self.frame_count += 1

        frame.pts = self._pts
        frame.time_base = Fraction(1, 90000)

        return frame


class PlayerWorldTrack(WorldTrack):
    """Video track supporting W/A/S/D and RESET actions."""

    def __init__(
        self,
        width: int | None = None,
        height: int | None = None,
        square_size: int = 60,
        step: int = 24,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            width=width,
            height=height,
            **kwargs,
        )

        self.square_size = square_size
        self.step = step

        self._lock = asyncio.Lock()

        self.x, self.y = self._center_coords()

        # Callback for structured latency logging.
        self.on_latency_measured: Callable[[float], None] | None = None

        # Callback for metadata transmission.
        self.on_frame_metadata: (
            Callable[[dict[str, Any]], None] | None
        ) = None

    def _center_coords(self) -> tuple[int, int]:
        """Return the centered player coordinates."""

        return (
            max(0, (self.width - self.square_size) // 2),
            max(0, (self.height - self.square_size) // 2),
        )

    def get_snapshot(self) -> dict[str, Any]:
        """Return player position, action and frame information."""

        max_x = max(0, self.width - self.square_size)
        max_y = max(0, self.height - self.square_size)

        return {
            "position": {
                "x": self.x,
                "y": self.y,
            },
            "last_action": self.last_action,
            "last_action_ms": self.last_action_ms,
            "action_to_frame_ms": self.action_to_frame_ms,
            "frame_count": self.frame_count,
            "square_size": self.square_size,
            "step": self.step,
            "bounds": {
                "max_x": max_x,
                "max_y": max_y,
            },
        }

    def get_capture_metadata(self) -> dict[str, Any]:
        """Return lightweight frame capture metadata."""

        return {
            "frame_count": self.frame_count,
            "position": {
                "x": self.x,
                "y": self.y,
            },
            "last_action": self.last_action,
            "last_action_ms": self.last_action_ms,
            "action_to_frame_ms": self.action_to_frame_ms,
        }

    async def handle_action(
        self,
        action: str,
        pressed: bool | None = True,
    ) -> tuple[int, int]:
        """Move the player square using W/A/S/D actions."""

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

            self._pending_action_ms = self.last_action_ms

            return self.x, self.y

    async def reset(self) -> tuple[int, int]:
        """Reset the player square and clear latency state."""

        async with self._lock:
            self._pts = 0
            self.frame_count = 0

            self.last_action = "RESET"
            self.last_action_ms = time.perf_counter() * 1000.0

            self.action_to_frame_ms = None
            self._pending_action_ms = None

            self.x, self.y = self._center_coords()

            return self.x, self.y

    async def recv(self) -> VideoFrame:
        """Generate a frame and report metadata when requested."""

        frame = await super().recv()

        img = frame.to_ndarray(format="bgr24")

        async with self._lock:
            h, w = img.shape[:2]

            self.height = h
            self.width = w

            max_x = max(0, self.width - self.square_size)
            max_y = max(0, self.height - self.square_size)

            self.x = min(max(0, self.x), max_x)
            self.y = min(max(0, self.y), max_y)

            x1 = int(self.x)
            y1 = int(self.y)

            x2 = int(self.x + self.square_size)
            y2 = int(self.y + self.square_size)

            cv2.rectangle(
                img,
                (x1, y1),
                (x2, y2),
                (255, 255, 255),
                thickness=-1,
            )

            out_frame = VideoFrame.from_ndarray(
                img,
                format="bgr24",
            )

            out_frame.pts = frame.pts
            out_frame.time_base = frame.time_base

            # Measure action-to-frame latency.
            if self._pending_action_ms is not None:
                frame_time_ms = time.perf_counter() * 1000.0

                self.action_to_frame_ms = round(
                    frame_time_ms - self._pending_action_ms,
                    2,
                )

                self._pending_action_ms = None

                if self.on_latency_measured is not None:
                    self.on_latency_measured(
                        self.action_to_frame_ms
                    )

            # Send metadata to the backend callback.
            if self.on_frame_metadata is not None:
                self.on_frame_metadata(
                    self.get_capture_metadata()
                )

            return out_frame
