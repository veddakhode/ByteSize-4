from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import logging
import time
from typing import Any, Callable

import cv2
import numpy as np
from aiortc import VideoStreamTrack
from av import VideoFrame

from backend.config import load_video_settings

try:
    import torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    torch = None

logger = logging.getLogger(__name__)


@dataclass
class RollingWindowBatch:
    """Aligned past-N latent/frame history and action embeddings."""

    latents: Any
    actions: Any
    lengths: int
    window_size: int


class LatentRollingBuffer:
    """Bounded rolling window of past N latents/frames and action embeddings."""

    def __init__(
        self,
        window_size: int = 8,
        action_dim: int = 4,
        latent_shape: tuple[int, ...] = (1, 16, 16),
        device: str = "cpu",
        dtype: str = "float32",
    ) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        if action_dim <= 0:
            raise ValueError("action_dim must be positive")

        self.window_size = window_size
        self.action_dim = action_dim
        self.latent_shape = latent_shape
        self.device = device
        self.dtype = dtype

        self._latents: deque[np.ndarray] = deque(maxlen=window_size)
        self._actions: deque[np.ndarray] = deque(maxlen=window_size)
        self._seen_count = 0

    def reset(self) -> None:
        self._latents.clear()
        self._actions.clear()
        self._seen_count = 0

    def encode_action(self, action: Any) -> np.ndarray:
        """Normalize W/A/S/D strings, dicts, sequences, or arrays into (action_dim,) float32."""
        vec = np.zeros((self.action_dim,), dtype=np.float32)
        if action is None:
            return vec

        if isinstance(action, str):
            key = action.strip().lower()
            mapping = {
                "w": 0,
                "forward": 0,
                "s": 1,
                "backward": 1,
                "a": 2,
                "left": 2,
                "d": 3,
                "right": 3,
            }
            if key in mapping and mapping[key] < self.action_dim:
                vec[mapping[key]] = 1.0
            return vec

        if isinstance(action, dict):
            for idx, k in enumerate(("w", "a", "s", "d")):
                if idx < self.action_dim and k in action:
                    vec[idx] = float(action[k])
            return vec

        arr = np.asarray(action, dtype=np.float32).reshape(-1)
        copy_len = min(len(arr), self.action_dim)
        vec[:copy_len] = arr[:copy_len]
        return vec

    def _normalize_latent(self, latent: Any) -> np.ndarray:
        if torch is not None and isinstance(latent, torch.Tensor):
            arr = latent.detach().cpu().numpy().astype(np.float32)
        elif latent is None:
            arr = np.zeros(self.latent_shape, dtype=np.float32)
        else:
            arr = np.asarray(latent, dtype=np.float32)

        if arr.shape != self.latent_shape:
            resized = np.zeros(self.latent_shape, dtype=np.float32)
            flat = arr.reshape(-1)
            target_flat = resized.reshape(-1)
            n = min(flat.size, target_flat.size)
            target_flat[:n] = flat[:n]
            return resized
        return arr

    def push(self, latent: Any, action: Any = None) -> None:
        self._latents.append(self._normalize_latent(latent))
        self._actions.append(self.encode_action(action))
        self._seen_count += 1

    def build_window(self, as_torch: bool = False) -> RollingWindowBatch:
        """Return cold-start zero-padded (1, N, ...) latent and action windows."""
        n = self.window_size
        latent_window = np.zeros((n, *self.latent_shape), dtype=np.float32)
        action_window = np.zeros((n, self.action_dim), dtype=np.float32)

        current_len = len(self._latents)
        if current_len > 0:
            latent_window[-current_len:] = np.stack(list(self._latents), axis=0)
            action_window[-current_len:] = np.stack(list(self._actions), axis=0)

        if as_torch and torch is not None:
            torch_dtype = getattr(torch, self.dtype, torch.float32)
            latents_out = (
                torch.from_numpy(latent_window)
                .to(device=self.device, dtype=torch_dtype)
                .unsqueeze(0)
            )
            actions_out = (
                torch.from_numpy(action_window)
                .to(device=self.device, dtype=torch_dtype)
                .unsqueeze(0)
            )
        else:
            latents_out = latent_window[None, ...]
            actions_out = action_window[None, ...]

        return RollingWindowBatch(
            latents=latents_out,
            actions=actions_out,
            lengths=current_len,
            window_size=n,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "window_size": self.window_size,
            "action_dim": self.action_dim,
            "latent_shape": list(self.latent_shape),
            "buffered_frames": len(self._latents),
            "total_pushed": self._seen_count,
            "device": self.device,
        }


class WorldTrack(VideoStreamTrack):
    """Base video track with snapshot, reset, and headless RGB rendering support."""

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

    def render_bgr_frame(self, advance_pts: bool = True) -> np.ndarray:
        """Render a blank BGR frame synchronously without WebRTC sleep."""
        frame_bgr = np.zeros(
            (int(self.height), int(self.width), 3),
            dtype=np.uint8,
        )
        if advance_pts:
            self._pts += int(90000 / self.fps)
            self.frame_count += 1
        return frame_bgr

    def render_rgb_frame(self, advance_pts: bool = True) -> np.ndarray:
        """Render a contiguous (H, W, 3) uint8 RGB observation for headless RL."""
        frame_bgr = self.render_bgr_frame(advance_pts=advance_pts)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    def render_rgb_obs(self, advance_pts: bool = True) -> np.ndarray:
        """Alias for WorldForgeEnv headless observation retrieval."""
        return self.render_rgb_frame(advance_pts=advance_pts)

    async def reset(self) -> None:
        """Reset frame, position and latency state."""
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

        frame_bgr = self.render_bgr_frame(advance_pts=True)
        frame = VideoFrame.from_ndarray(
            frame_bgr,
            format="bgr24",
        )
        frame.pts = self._pts
        frame.time_base = Fraction(1, 90000)
        return frame


class PlayerWorldTrack(WorldTrack):
    """Video track supporting W/A/S/D, RESET actions, and headless RGB observations."""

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
        self.on_frame_metadata: Callable[[dict[str, Any]], None] | None = None

    def _center_coords(self) -> tuple[int, int]:
        """Return the centered player coordinates."""
        return (
            max(0, (self.width - self.square_size) // 2),
            max(0, (self.height - self.square_size) // 2),
        )

    def _apply_action_sync(
        self,
        action: str,
        pressed: bool | None = True,
    ) -> tuple[int, int]:
        """Synchronously apply a W/A/S/D or RESET action to player state."""
        if pressed is False:
            return self.x, self.y

        key = (action or "").strip().upper()
        if key == "RESET":
            self.frame_count = 0
            self.last_action = "RESET"
            self.last_action_ms = time.perf_counter() * 1000.0
            self.action_to_frame_ms = None
            self._pending_action_ms = None
            self.x, self.y = self._center_coords()
            return self.x, self.y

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

        max_x = max(0, self.width - self.square_size)
        max_y = max(0, self.height - self.square_size)
        self.x = min(max(0, self.x + dx), max_x)
        self.y = min(max(0, self.y + dy), max_y)
        self.last_action = key
        self.last_action_ms = time.perf_counter() * 1000.0
        self.action_to_frame_ms = None
        self._pending_action_ms = self.last_action_ms
        return self.x, self.y

    def _draw_player_bgr(self, img: np.ndarray) -> np.ndarray:
        """Draw the player square onto the given BGR image and update metrics."""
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

        # Measure action-to-frame latency.
        if self._pending_action_ms is not None:
            frame_time_ms = time.perf_counter() * 1000.0
            self.action_to_frame_ms = round(
                frame_time_ms - self._pending_action_ms,
                2,
            )
            self._pending_action_ms = None
            if self.on_latency_measured is not None:
                self.on_latency_measured(self.action_to_frame_ms)

        # Send metadata to the backend callback.
        if self.on_frame_metadata is not None:
            self.on_frame_metadata(self.get_capture_metadata())

        return img

    def render_bgr_frame(self, advance_pts: bool = True) -> np.ndarray:
        """Render the player square synchronously as a BGR uint8 array."""
        img = super().render_bgr_frame(advance_pts=advance_pts)
        return self._draw_player_bgr(img)

    def render_rgb_frame(self, advance_pts: bool = True) -> np.ndarray:
        """Render the player square synchronously as a contiguous (H, W, 3) uint8 RGB array."""
        img_bgr = self.render_bgr_frame(advance_pts=advance_pts)
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    def reset_obs(self) -> np.ndarray:
        """Headless RL reset returning an initial contiguous RGB observation."""
        self._apply_action_sync("RESET")
        return self.render_rgb_frame(advance_pts=True)

    def step_obs(self, action: str | None = None) -> np.ndarray:
        """Headless RL step applying an action and returning a contiguous RGB observation."""
        if action is not None:
            self._apply_action_sync(action, pressed=True)
        return self.render_rgb_frame(advance_pts=True)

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

        async with self._lock:
            return self._apply_action_sync(key, pressed=pressed)

    async def reset(self) -> tuple[int, int]:
        """Reset the player square and clear latency state."""
        async with self._lock:
            return self._apply_action_sync("RESET")

    async def recv(self) -> VideoFrame:
        """Generate a frame and report metadata when requested."""
        frame = await super().recv()
        img = frame.to_ndarray(format="bgr24")
        async with self._lock:
            img = self._draw_player_bgr(img)
            out_frame = VideoFrame.from_ndarray(
                img,
                format="bgr24",
            )
            out_frame.pts = frame.pts
            out_frame.time_base = frame.time_base
            return out_frame


class NeuralWorldTrack(PlayerWorldTrack):
    """Neural track with optimized frame resizing, RGB24 conversion, and rolling window."""

    def __init__(
        self,
        model: Any = None,
        window_size: int = 8,
        action_dim: int = 4,
        latent_shape: tuple[int, ...] = (1, 16, 16),
        device: str = "cpu",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.model = model
        self.device = device
        self.latent_buffer = LatentRollingBuffer(
            window_size=window_size,
            action_dim=action_dim,
            latent_shape=latent_shape,
            device=device,
        )
        self._last_window_lengths = 0
        self.inference_ms: float = 0.0
        self.resize_rgb_ms: float = 0.0
        self.last_model_error: str | None = None

        # Cached target dimensions and reusable buffers for 30 FPS smoothness.
        self._target_h = latent_shape[-2] if len(latent_shape) >= 2 else 16
        self._target_w = latent_shape[-1] if len(latent_shape) >= 1 else 16
        self._resize_interp = (
            cv2.INTER_NEAREST
            if max(self._target_h, self._target_w) <= 32
            else cv2.INTER_LINEAR
        )
        self._gray_resized_buf = np.empty(
            (self._target_h, self._target_w),
            dtype=np.uint8,
        )
        self._resized_bgr_buf = np.empty(
            (self._target_h, self._target_w, 3),
            dtype=np.uint8,
        )
        self._mid_bgr_buf: np.ndarray | None = None
        self._cached_src_shape: tuple[int, int] | None = None
        self._use_two_stage = False

        self._rgb24_buf: np.ndarray | None = None
        self._last_rgb24: np.ndarray | None = None

        # Precompute lookup table for fast uint8 -> float32 normalization.
        self._norm_lut = np.arange(256, dtype=np.float32) * (1.0 / 255.0)

    def _ensure_resize_plan(self, h: int, w: int) -> None:
        if self._cached_src_shape == (h, w):
            return
        self._cached_src_shape = (h, w)
        if h > self._target_h * 2 and w > self._target_w * 2:
            mid_h = max(self._target_h, h // 2)
            mid_w = max(self._target_w, w // 2)
            self._use_two_stage = True
            self._mid_bgr_buf = np.empty((mid_h, mid_w, 3), dtype=np.uint8)
        else:
            self._use_two_stage = False
            self._mid_bgr_buf = None

    def _resize_to_rgb24(
        self,
        array: Any,
        target_h: int,
        target_w: int,
    ) -> np.ndarray:
        """Validate and resize an image/tensor output into (target_h, target_w, 3) uint8 RGB24."""
        if target_h <= 0 or target_w <= 0:
            raise ValueError(f"Invalid target RGB24 dimensions: {target_w}x{target_h}")

        if torch is not None and isinstance(array, torch.Tensor):
            arr = array.detach().cpu().numpy()
        elif array is None:
            raise ValueError("Cannot convert None to RGB24")
        else:
            arr = np.asarray(array)

        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            arr = np.transpose(arr, (1, 2, 0))

        if arr.ndim == 2:
            rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            rgb = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2RGB)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            rgb = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
        elif arr.ndim == 3 and arr.shape[2] == 3:
            rgb = arr
        else:
            raise ValueError(f"Unsupported RGB24 array shape: {arr.shape}")

        if rgb.dtype != np.uint8:
            if np.issubdtype(rgb.dtype, np.floating):
                max_val = float(np.max(rgb)) if rgb.size else 0.0
                scale = 255.0 if max_val <= 1.0 else 1.0
                rgb = np.clip(rgb * scale, 0, 255).astype(np.uint8)
            else:
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)

        if rgb.shape[0] != target_h or rgb.shape[1] != target_w:
            interp = (
                cv2.INTER_AREA
                if (rgb.shape[0] > target_h or rgb.shape[1] > target_w)
                else cv2.INTER_LINEAR
            )
            rgb = cv2.resize(rgb, (target_w, target_h), interpolation=interp)

        return np.ascontiguousarray(rgb, dtype=np.uint8)

    def _frame_to_rgb24(
        self,
        frame: VideoFrame | None = None,
        bgr_img: np.ndarray | None = None,
    ) -> np.ndarray:
        """Convert frame or BGR image to RGB24 reusing a pre-allocated buffer."""
        if bgr_img is not None:
            h, w = bgr_img.shape[:2]
            if (
                self._rgb24_buf is None
                or self._rgb24_buf.shape != (h, w, 3)
                or not self._rgb24_buf.flags["C_CONTIGUOUS"]
            ):
                self._rgb24_buf = np.empty((h, w, 3), dtype=np.uint8)
            cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB, dst=self._rgb24_buf)
            rgb = self._rgb24_buf
        elif frame is not None:
            rgb = np.ascontiguousarray(frame.to_ndarray(format="rgb24"))
            self._rgb24_buf = rgb
        else:
            raise ValueError("Either frame or bgr_img must be provided")
        self._last_rgb24 = rgb
        return rgb

    def _frame_to_latent(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Downsample BGR frame into a lightweight latent array using cached buffers."""
        h, w = frame_bgr.shape[:2]
        self._ensure_resize_plan(h, w)

        if h == self._target_h and w == self._target_w:
            cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY, dst=self._gray_resized_buf)
        else:
            src = frame_bgr
            if self._use_two_stage and self._mid_bgr_buf is not None:
                mid_h, mid_w = self._mid_bgr_buf.shape[:2]
                cv2.resize(
                    src,
                    (mid_w, mid_h),
                    dst=self._mid_bgr_buf,
                    interpolation=cv2.INTER_NEAREST,
                )
                src = self._mid_bgr_buf

            cv2.resize(
                src,
                (self._target_w, self._target_h),
                dst=self._resized_bgr_buf,
                interpolation=self._resize_interp,
            )
            cv2.cvtColor(
                self._resized_bgr_buf,
                cv2.COLOR_BGR2GRAY,
                dst=self._gray_resized_buf,
            )

        latent = np.zeros(self.latent_buffer.latent_shape, dtype=np.float32)
        flat_out = latent.reshape(-1)
        flat_gray = self._gray_resized_buf.reshape(-1)
        n = min(flat_out.size, flat_gray.size)
        flat_out[:n] = self._norm_lut[flat_gray[:n]]
        return latent

    def _run_model_sync(self, latents: Any, actions: Any) -> Any:
        """Invoke distilled model via predict() or __call__ safely."""
        if self.model is None:
            return None
        predict_fn = getattr(self.model, "predict", None)
        if torch is not None and isinstance(latents, torch.Tensor):
            with torch.no_grad():
                if callable(predict_fn):
                    return predict_fn(latents, actions)
                if callable(self.model):
                    return self.model(latents, actions)
        else:
            if callable(predict_fn):
                return predict_fn(latents, actions)
            if callable(self.model):
                return self.model(latents, actions)
        return None

    def _build_rgb24_frame(
        self,
        rgb: np.ndarray,
        pts: int | None,
        time_base: Fraction | None,
    ) -> VideoFrame:
        out_frame = VideoFrame.from_ndarray(rgb, format="rgb24")
        out_frame.pts = pts
        out_frame.time_base = time_base
        return out_frame

    def _reset_neural_state(self) -> None:
        self.latent_buffer.reset()
        self._last_window_lengths = 0
        self.inference_ms = 0.0
        self.resize_rgb_ms = 0.0
        self.last_model_error = None
        self._last_rgb24 = None
        self._cached_src_shape = None
        self._mid_bgr_buf = None

    def push_latent_step(self, latent: Any, action: Any = None) -> RollingWindowBatch:
        """Push a latent/frame and action embedding, returning the padded past-N window."""
        self.latent_buffer.push(latent, action=action)
        use_torch = self.model is not None and torch is not None
        batch = self.latent_buffer.build_window(as_torch=use_torch)
        self._last_window_lengths = batch.lengths
        return batch

    def render_rgb_frame(self, advance_pts: bool = True) -> np.ndarray:
        """Synchronous headless RGB24 observation including latent buffer and model inference."""
        target_h = max(1, int(self.height))
        target_w = max(1, int(self.width))

        t_prep = time.perf_counter()
        try:
            img_bgr = super().render_bgr_frame(advance_pts=advance_pts)
            latent = self._frame_to_latent(img_bgr)
            base_rgb = self._frame_to_rgb24(bgr_img=img_bgr)
            if base_rgb.shape[:2] != (target_h, target_w):
                base_rgb = self._resize_to_rgb24(base_rgb, target_h, target_w)
        except Exception as exc:
            logger.warning("Headless frame prep/RGB24 conversion failed: %s", exc)
            base_rgb = (
                self._last_rgb24
                if self._last_rgb24 is not None and self._last_rgb24.shape == (target_h, target_w, 3)
                else np.zeros((target_h, target_w, 3), dtype=np.uint8)
            )
            latent = np.zeros(self.latent_buffer.latent_shape, dtype=np.float32)
        self.resize_rgb_ms = round((time.perf_counter() - t_prep) * 1000.0, 3)

        t0 = time.perf_counter()
        batch = self.push_latent_step(latent, action=self.last_action)
        out_rgb = base_rgb

        if self.model is not None and (
            callable(self.model) or callable(getattr(self.model, "predict", None))
        ):
            try:
                model_out = self._run_model_sync(batch.latents, batch.actions)
                self.last_model_error = None
                if isinstance(model_out, dict):
                    model_out = model_out.get("frame", model_out.get("rgb"))
                if model_out is not None:
                    out_rgb = self._resize_to_rgb24(model_out, target_h, target_w)
                    self._last_rgb24 = out_rgb
            except Exception as exc:
                self.last_model_error = str(exc)
                logger.warning("Headless distilled model inference failed; using fallback RGB24: %s", exc)
                out_rgb = (
                    self._last_rgb24
                    if self._last_rgb24 is not None and self._last_rgb24.shape == (target_h, target_w, 3)
                    else base_rgb
                )

        self.inference_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return np.ascontiguousarray(out_rgb, dtype=np.uint8)

    def reset_obs(self) -> np.ndarray:
        """Headless RL reset clearing neural state and returning an initial RGB observation."""
        self._apply_action_sync("RESET")
        self._reset_neural_state()
        return self.render_rgb_frame(advance_pts=True)

    def step_obs(self, action: str | None = None) -> np.ndarray:
        """Headless RL step advancing player and neural state, returning an RGB observation."""
        if action is not None:
            self._apply_action_sync(action, pressed=True)
        return self.render_rgb_frame(advance_pts=True)

    def get_snapshot(self) -> dict[str, Any]:
        snap = super().get_snapshot()
        snap["latent_buffer"] = self.latent_buffer.snapshot()
        snap["last_window_lengths"] = self._last_window_lengths
        snap["inference_ms"] = self.inference_ms
        snap["resize_rgb_ms"] = self.resize_rgb_ms
        snap["last_model_error"] = self.last_model_error
        return snap

    async def reset(self) -> tuple[int, int]:
        pos = await super().reset()
        self._reset_neural_state()
        return pos

    async def recv(self) -> VideoFrame:
        frame = await super().recv()
        target_h = max(1, int(self.height))
        target_w = max(1, int(self.width))

        t_prep = time.perf_counter()
        try:
            img = frame.to_ndarray(format="bgr24")
            latent = self._frame_to_latent(img)
            base_rgb = self._frame_to_rgb24(frame, bgr_img=img)
            if base_rgb.shape[:2] != (target_h, target_w):
                base_rgb = self._resize_to_rgb24(base_rgb, target_h, target_w)
        except Exception as exc:
            logger.warning("Frame prep/RGB24 conversion failed: %s", exc)
            base_rgb = (
                self._last_rgb24
                if self._last_rgb24 is not None and self._last_rgb24.shape == (target_h, target_w, 3)
                else np.zeros((target_h, target_w, 3), dtype=np.uint8)
            )
            latent = np.zeros(self.latent_buffer.latent_shape, dtype=np.float32)
        self.resize_rgb_ms = round((time.perf_counter() - t_prep) * 1000.0, 3)

        t0 = time.perf_counter()
        batch = self.push_latent_step(latent, action=self.last_action)
        out_rgb = base_rgb

        if self.model is not None and (
            callable(self.model) or callable(getattr(self.model, "predict", None))
        ):
            try:
                model_out = await asyncio.to_thread(
                    self._run_model_sync,
                    batch.latents,
                    batch.actions,
                )
                self.last_model_error = None
                if isinstance(model_out, dict):
                    model_out = model_out.get("frame", model_out.get("rgb"))
                if model_out is not None:
                    out_rgb = self._resize_to_rgb24(model_out, target_h, target_w)
                    self._last_rgb24 = out_rgb
            except Exception as exc:
                self.last_model_error = str(exc)
                logger.warning("Distilled model inference failed; using fallback RGB24: %s", exc)
                out_rgb = (
                    self._last_rgb24
                    if self._last_rgb24 is not None and self._last_rgb24.shape == (target_h, target_w, 3)
                    else base_rgb
                )

        self.inference_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return self._build_rgb24_frame(out_rgb, frame.pts, frame.time_base)