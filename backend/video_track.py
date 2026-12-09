"""Dummy WebRTC video track for Week 1 Day 1 streaming verification."""

import asyncio
import fractions
import time

import numpy as np
from aiortc import VideoStreamTrack
from av import VideoFrame


class DummyWorldTrack(VideoStreamTrack):
    """Generates a 30 FPS animated test pattern simulating a neural world stream."""

    kind = "video"

    def __init__(self, width: int = 320, height: int = 240, fps: int = 30) -> None:
        super().__init__()
        self.width = width
        self.height = height
        self.fps = fps
        self._frame_interval = 1.0 / fps
        self._frame_count = 0
        self._start_time: float | None = None

        # Precompute coordinate grids for fast procedural frame generation
        x = np.linspace(0, 1, width, dtype=np.float32)
        y = np.linspace(0, 1, height, dtype=np.float32)
        self._x_grid, self._y_grid = np.meshgrid(x, y)

    async def recv(self) -> VideoFrame:
        if self._start_time is None:
            self._start_time = time.monotonic()

        target_time = self._start_time + self._frame_count * self._frame_interval
        delay = target_time - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)

        t = self._frame_count * 0.08
        # Animated gradient + moving square to verify smooth WebRTC frame delivery
        r = ((np.sin(self._x_grid * 6.28 + t) * 0.5 + 0.5) * 255).astype(np.uint8)
        g = ((np.cos(self._y_grid * 6.28 - t) * 0.5 + 0.5) * 255).astype(np.uint8)
        b = np.full((self.height, self.width), 96, dtype=np.uint8)
        rgb = np.stack([r, g, b], axis=-1)

        # Draw a moving white box so motion is unmistakably visible
        box_size = 32
        bx = int((np.sin(t * 1.3) * 0.5 + 0.5) * (self.width - box_size))
        by = int((np.cos(t * 0.9) * 0.5 + 0.5) * (self.height - box_size))
        rgb[by : by + box_size, bx : bx + box_size] = 255

        frame = VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts = self._frame_count
        frame.time_base = fractions.Fraction(1, self.fps)
        self._frame_count += 1
        return frame
