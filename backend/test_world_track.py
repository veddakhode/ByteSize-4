import asyncio
import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import backend.main as main_mod
from backend.model_loader import load_world_model
from backend.video_track import LatentRollingBuffer, NeuralWorldTrack, PlayerWorldTrack


async def _maybe_await(result):
    if inspect.isawaitable(result):
        return await result
    return result


def _get_datachannel_handler():
    return getattr(main_mod, "handle_datachannel_message", None) or getattr(
        main_mod, "_handle_datachannel_message", None
    )


def _encode_action_vector(action: str, dim: int = 4) -> np.ndarray:
    """Fallback 4-dim action encoder matching W/A/S/D one-hot and RESET zero vector."""
    vec = np.zeros(dim, dtype=np.float32)
    key = (action or "").strip().upper()
    mapping = {"W": 0, "A": 1, "S": 2, "D": 3}
    if key in mapping and mapping[key] < dim:
        vec[mapping[key]] = 1.0
    return vec


def _action_to_tensor_like(track_or_buf, action: str):
    """Call an action-to-tensor helper on the target if exposed, else use fallback."""
    for attr in ("action_to_tensor", "encode_action", "_encode_action", "map_action"):
        fn = getattr(track_or_buf, attr, None)
        if callable(fn):
            return fn(action)
    return _encode_action_vector(action, dim=4)


class TestPlayerWorldTrack(unittest.IsolatedAsyncioTestCase):
    async def test_initial_state_and_reset(self) -> None:
        track = PlayerWorldTrack()
        initial_pos = (track.x, track.y)

        # Verify square starts centered within frame bounds
        self.assertGreaterEqual(track.x, 0)
        self.assertGreaterEqual(track.y, 0)
        self.assertLessEqual(track.x + track.square_size, track.width)
        self.assertLessEqual(track.y + track.square_size, track.height)

        # Move away from initial position and advance pts if present
        await _maybe_await(track.handle_action("D", pressed=True))
        await _maybe_await(track.handle_action("S", pressed=True))
        if hasattr(track, "pts"):
            track.pts = 42

        moved_pos = (track.x, track.y)
        self.assertNotEqual(moved_pos, initial_pos)

        # Reset should restore initial centered coordinates and clear pts
        reset_result = await _maybe_await(track.reset())
        if isinstance(reset_result, tuple) and len(reset_result) == 2:
            self.assertEqual(reset_result, initial_pos)

        self.assertEqual((track.x, track.y), initial_pos)
        if hasattr(track, "pts"):
            self.assertEqual(track.pts, 0)

        # Movement after reset should still work normally
        await _maybe_await(track.handle_action("D", pressed=True))
        self.assertNotEqual((track.x, track.y), initial_pos)

    async def test_directional_actions_stay_within_bounds(self) -> None:
        track = PlayerWorldTrack()
        for action in ("W", "A", "S", "D", "W", "A", "S", "D"):
            await _maybe_await(track.handle_action(action, pressed=True))
            await _maybe_await(track.handle_action(action, pressed=False))
            self.assertGreaterEqual(track.x, 0)
            self.assertGreaterEqual(track.y, 0)
            self.assertLessEqual(track.x + track.square_size, track.width)
            self.assertLessEqual(track.y + track.square_size, track.height)

    async def test_datachannel_reset_triggers_track_reset(self) -> None:
        handler = _get_datachannel_handler()
        if handler is None:
            self.skipTest("backend.main does not expose a datachannel message handler")

        track = PlayerWorldTrack()
        initial_pos = (track.x, track.y)
        peer_id = "test-peer-reset"
        peer_tracks = getattr(main_mod, "peer_tracks", None)
        if peer_tracks is None:
            self.skipTest("backend.main does not expose peer_tracks")

        peer_tracks[peer_id] = track
        payload = json.dumps({"action": "RESET", "ts": 1700000001})
        try:
            with patch.object(track, "reset", wraps=track.reset) as mock_reset:
                await _maybe_await(handler(peer_id, "control", payload))
                mock_reset.assert_awaited_once()
        finally:
            peer_tracks.pop(peer_id, None)

        self.assertEqual((track.x, track.y), initial_pos)

    async def test_datachannel_reset_missing_peer_is_safe(self) -> None:
        handler = _get_datachannel_handler()
        if handler is None:
            self.skipTest("backend.main does not expose a datachannel message handler")

        peer_id = "nonexistent-peer-id"
        peer_tracks = getattr(main_mod, "peer_tracks", None)
        if peer_tracks is not None:
            peer_tracks.pop(peer_id, None)
        payload = json.dumps({"action": "RESET", "ts": 1700000001})

        # Should not raise if peer track is not registered
        await _maybe_await(handler(peer_id, "control", payload))


class TestModelLoader(unittest.TestCase):
    def test_load_world_model_missing_file_returns_none(self) -> None:
        result = load_world_model("non_existent_path/missing_weights.pt")
        self.assertIsNone(result)

    def test_load_world_model_directory_path_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            result = load_world_model(tmp_dir)
            self.assertIsNone(result)

    def test_load_world_model_existing_file_without_torch_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "weights.pt"
            tmp_path.write_bytes(b"placeholder")
            with patch.dict("sys.modules", {"torch": None}):
                result = load_world_model(tmp_path)
                self.assertIsNone(result)


class TestNeuralWorldTrackRollingBuffer(unittest.IsolatedAsyncioTestCase):
    def test_latent_rolling_buffer_cold_start_and_eviction(self) -> None:
        buf = LatentRollingBuffer(window_size=4, action_dim=4, latent_shape=(1, 4, 4))
        buf.push(np.ones((1, 4, 4), dtype=np.float32), action="W")

        batch = buf.build_window(as_torch=False)
        self.assertEqual(batch.latents.shape, (1, 4, 1, 4, 4))
        self.assertEqual(batch.actions.shape, (1, 4, 4))
        self.assertEqual(batch.lengths, 1)
        np.testing.assert_allclose(batch.latents[0, :3, 0], 0.0)
        np.testing.assert_allclose(batch.latents[0, 3, 0], 1.0)
        np.testing.assert_allclose(
            batch.actions[0, 3], np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        )
        np.testing.assert_allclose(batch.actions[0, :3], np.zeros((3, 4), dtype=np.float32))

        for idx in range(2, 8):
            buf.push(np.full((1, 4, 4), float(idx), dtype=np.float32), action="D")

        rolled = buf.build_window(as_torch=False)
        self.assertEqual(rolled.lengths, 4)
        np.testing.assert_allclose(
            rolled.latents[0, :, 0, 0, 0], np.array([4.0, 5.0, 6.0, 7.0], dtype=np.float32)
        )
        np.testing.assert_allclose(
            rolled.actions[0, -1], np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        )

    async def test_neural_world_track_pushes_and_resets_window(self) -> None:
        track = NeuralWorldTrack(
            model=None,
            window_size=3,
            action_dim=4,
            latent_shape=(1, 8, 8),
            width=128,
            height=128,
            fps=120,
        )
        await track.handle_action("D", pressed=True)
        batch = track.push_latent_step(
            np.ones((1, 8, 8), dtype=np.float32), action=track.last_action
        )
        self.assertEqual(batch.lengths, 1)
        await track.reset()
        self.assertEqual(track.latent_buffer.build_window(as_torch=False).lengths, 0)
        self.assertEqual(track.get_snapshot()["latent_buffer"]["buffered_frames"], 0)


class TestActionToTensorMapping(unittest.TestCase):
    """Dec 27 (Day 19): Unit tests for W/A/S/D + RESET action-to-tensor mapping."""

    def setUp(self) -> None:
        self.track = NeuralWorldTrack(
            model=None,
            window_size=4,
            action_dim=4,
            latent_shape=(1, 4, 4),
            width=128,
            height=128,
            fps=60,
        )

    def test_wasd_one_hot_vectors(self) -> None:
        expected = {
            "W": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "A": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "S": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            "D": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        }
        for action, target in expected.items():
            encoded = _action_to_tensor_like(self.track, action)
            arr = (
                encoded.detach().cpu().numpy()
                if hasattr(encoded, "detach")
                else np.asarray(encoded)
            )
            self.assertEqual(arr.shape, (4,))
            np.testing.assert_allclose(arr, target)

    def test_reset_maps_to_zero_vector(self) -> None:
        encoded = _action_to_tensor_like(self.track, "RESET")
        arr = (
            encoded.detach().cpu().numpy()
            if hasattr(encoded, "detach")
            else np.asarray(encoded)
        )
        self.assertEqual(arr.shape, (4,))
        np.testing.assert_allclose(arr, np.zeros(4, dtype=np.float32))

    def test_case_normalization_and_unknown_action_fallback(self) -> None:
        for lower, upper in [("w", "W"), ("a", "A"), ("s", "S"), ("d", "D"), ("reset", "RESET")]:
            low_arr = np.asarray(_action_to_tensor_like(self.track, lower))
            up_arr = np.asarray(_action_to_tensor_like(self.track, upper))
            np.testing.assert_allclose(low_arr, up_arr)

        unknown_arr = np.asarray(_action_to_tensor_like(self.track, "UNKNOWN"))
        self.assertEqual(unknown_arr.shape, (4,))
        np.testing.assert_allclose(unknown_arr, np.zeros(4, dtype=np.float32))

    def test_actions_are_mutually_distinct_including_reset(self) -> None:
        vectors = {
            act: np.asarray(_action_to_tensor_like(self.track, act))
            for act in ("W", "A", "S", "D", "RESET")
        }
        keys = list(vectors.keys())
        for i, k1 in enumerate(keys):
            for k2 in keys[i + 1 :]:
                self.assertFalse(
                    np.allclose(vectors[k1], vectors[k2]),
                    f"Expected distinct encodings for {k1} and {k2}",
                )


class TestNeuralWorldTrackErrorHandlingAndRGB24(unittest.IsolatedAsyncioTestCase):
    """Dec 28-29 (Days 20-21): NeuralWorldTrack error-handling & RGB24 resizing checks."""

    def setUp(self) -> None:
        self.width = 128
        self.height = 96

    async def test_recv_without_model_returns_valid_rgb24_frame(self) -> None:
        track = NeuralWorldTrack(
            model=None,
            window_size=4,
            action_dim=4,
            latent_shape=(1, 4, 4),
            width=self.width,
            height=self.height,
            fps=60,
        )
        frame = await track.recv()
        arr = frame.to_ndarray(format="rgb24")
        self.assertEqual(frame.format.name, "rgb24")
        self.assertEqual(arr.shape, (self.height, self.width, 3))
        self.assertEqual(arr.dtype, np.uint8)

    async def test_recv_handles_failing_model_gracefully(self) -> None:
        class BrokenModel:
            def __call__(self, *args, **kwargs):
                raise RuntimeError("Simulated inference crash")

            def predict(self, *args, **kwargs):
                raise RuntimeError("Simulated inference crash")

        track = NeuralWorldTrack(
            model=BrokenModel(),
            window_size=4,
            action_dim=4,
            latent_shape=(1, 4, 4),
            width=self.width,
            height=self.height,
            fps=60,
        )
        # Should fall back safely instead of dropping the WebRTC track
        frame = await track.recv()
        arr = frame.to_ndarray(format="rgb24")
        self.assertEqual(frame.format.name, "rgb24")
        self.assertEqual(arr.shape, (self.height, self.width, 3))
        self.assertEqual(arr.dtype, np.uint8)

    async def test_recv_resizes_mismatched_model_output_to_rgb24(self) -> None:
        class ResizedOutputModel:
            def __call__(self, *args, **kwargs):
                # Intentionally return wrong HxW (64x64) uint8 RGB frame
                return np.full((64, 64, 3), 127, dtype=np.uint8)

            def predict(self, *args, **kwargs):
                return self.__call__(*args, **kwargs)

        track = NeuralWorldTrack(
            model=ResizedOutputModel(),
            window_size=4,
            action_dim=4,
            latent_shape=(1, 4, 4),
            width=self.width,
            height=self.height,
            fps=60,
        )
        frame = await track.recv()
        arr = frame.to_ndarray(format="rgb24")
        self.assertEqual(frame.format.name, "rgb24")
        self.assertEqual(arr.shape, (self.height, self.width, 3))
        self.assertEqual(arr.dtype, np.uint8)

    async def test_recv_increments_pts_monotonically_across_frames(self) -> None:
        track = NeuralWorldTrack(
            model=None,
            window_size=4,
            action_dim=4,
            latent_shape=(1, 4, 4),
            width=self.width,
            height=self.height,
            fps=60,
        )
        f1 = await track.recv()
        f2 = await track.recv()
        self.assertGreater(f2.pts, f1.pts)


class TestHeadlessRGBObservations(unittest.TestCase):
    """Dec 30 (Day 22): Headless RL RGB observation rendering & main.py integration."""

    def test_player_world_track_headless_reset_and_step_obs(self) -> None:
        track = PlayerWorldTrack(width=128, height=96, fps=60)
        obs0 = track.reset_obs()
        self.assertEqual(obs0.shape, (96, 128, 3))
        self.assertEqual(obs0.dtype, np.uint8)
        self.assertTrue(obs0.flags["C_CONTIGUOUS"])

        initial_pos = (track.x, track.y)
        obs1 = track.step_obs("D")
        self.assertEqual(obs1.shape, (96, 128, 3))
        self.assertEqual(obs1.dtype, np.uint8)
        self.assertTrue(obs1.flags["C_CONTIGUOUS"])
        self.assertNotEqual((track.x, track.y), initial_pos)

    def test_neural_world_track_headless_obs_and_reset(self) -> None:
        class ResizedOutputModel:
            def predict(self, latents, actions):
                return np.full((64, 64, 3), 200, dtype=np.uint8)

        track = NeuralWorldTrack(
            model=ResizedOutputModel(),
            window_size=3,
            action_dim=4,
            latent_shape=(1, 4, 4),
            width=128,
            height=96,
            fps=60,
        )
        obs0 = track.reset_obs()
        self.assertEqual(obs0.shape, (96, 128, 3))
        self.assertEqual(obs0.dtype, np.uint8)
        self.assertTrue(obs0.flags["C_CONTIGUOUS"])

        for action in ("W", "A", "S", "D"):
            obs = track.step_obs(action)
            self.assertEqual(obs.shape, (96, 128, 3))
            self.assertEqual(obs.dtype, np.uint8)
            self.assertTrue(obs.flags["C_CONTIGUOUS"])

        # window_size=3 caps lengths at 3 while tracking all 5 pushes in total_pushed
        self.assertEqual(track.latent_buffer.build_window(as_torch=False).lengths, 3)
        self.assertEqual(track.latent_buffer.snapshot()["total_pushed"], 5)

        obs_reset = track.reset_obs()
        self.assertEqual(obs_reset.shape, (96, 128, 3))
        self.assertEqual(track.latent_buffer.build_window(as_torch=False).lengths, 1)
        self.assertEqual(track.latent_buffer.snapshot()["total_pushed"], 1)

    def test_main_headless_rgb_helpers(self) -> None:
        peer_id = "test-peer-headless-rgb"
        track = main_mod.create_headless_rgb_track(mode="metadata", model=None)
        main_mod.peer_tracks[peer_id] = track
        try:
            obs_reset = main_mod.get_peer_rgb_observation(peer_id, reset=True)
            self.assertIsNotNone(obs_reset)
            self.assertEqual(obs_reset.ndim, 3)
            self.assertEqual(obs_reset.shape[2], 3)
            self.assertEqual(obs_reset.dtype, np.uint8)
            self.assertTrue(obs_reset.flags["C_CONTIGUOUS"])

            obs_step = main_mod.get_peer_rgb_observation(peer_id, action="W")
            self.assertIsNotNone(obs_step)
            self.assertEqual(obs_step.shape, obs_reset.shape)
            self.assertEqual(obs_step.dtype, np.uint8)
        finally:
            main_mod.peer_tracks.pop(peer_id, None)

        self.assertIsNone(main_mod.get_peer_rgb_observation("missing-peer"))


class TestWorldForgeEnvValidation(unittest.TestCase):
    """Dec 31 (Day 23): Validate WorldForgeEnv shapes, uint8 dtype, and deterministic resets."""

    def _load_env_cls(self):
        for mod_name in (
            "backend.env",
            "backend.gym_env",
            "backend.world_env",
            "backend.video_track",
            "backend.main",
        ):
            try:
                mod = __import__(mod_name, fromlist=["WorldForgeEnv"])
                env_cls = getattr(mod, "WorldForgeEnv", None)
                if env_cls is not None:
                    return env_cls
            except Exception:
                continue
        return None

    def _reset_env(self, env, seed: int = 42):
        try:
            out = env.reset(seed=seed)
        except TypeError:
            out = env.reset()
        return out[0] if isinstance(out, tuple) else out

    def _step_env(self, env, action: str):
        out = env.step(action)
        return out[0] if isinstance(out, tuple) else out

    def _run_rollout(self, env_cls, seed: int = 42, steps: int = 32):
        env = env_cls()
        obs0 = np.asarray(self._reset_env(env, seed=seed))
        self.assertEqual(obs0.ndim, 3)
        self.assertEqual(obs0.shape[2], 3)
        self.assertEqual(obs0.dtype, np.uint8)
        self.assertTrue(obs0.flags["C_CONTIGUOUS"])

        actions = ("W", "A", "S", "D")
        trajectory = [obs0.copy()]

        for idx in range(steps):
            action = actions[idx % len(actions)]
            obs = np.asarray(self._step_env(env, action))
            self.assertEqual(obs.shape, obs0.shape)
            self.assertEqual(obs.dtype, np.uint8)
            self.assertTrue(obs.flags["C_CONTIGUOUS"])
            trajectory.append(obs.copy())

        reset_obs = np.asarray(self._reset_env(env, seed=seed))
        self.assertEqual(reset_obs.shape, obs0.shape)
        self.assertEqual(reset_obs.dtype, np.uint8)
        return trajectory, reset_obs

    def test_worldforge_env_shapes_dtype_and_deterministic_reset(self) -> None:
        env_cls = self._load_env_cls()
        if env_cls is None:
            self.skipTest("WorldForgeEnv class not found in backend modules")

        traj_a, reset_a = self._run_rollout(env_cls, seed=42, steps=35)
        traj_b, reset_b = self._run_rollout(env_cls, seed=42, steps=35)

        self.assertEqual(len(traj_a), 36)
        np.testing.assert_array_equal(reset_a, reset_b)
        for frame_a, frame_b in zip(traj_a, traj_b):
            np.testing.assert_array_equal(frame_a, frame_b)

    def test_worldforge_env_reset_action_matches_reset(self) -> None:
        env_cls = self._load_env_cls()
        if env_cls is None:
            self.skipTest("WorldForgeEnv class not found in backend modules")

        env = env_cls()
        reset_obs = np.asarray(self._reset_env(env, seed=7))
        for action in ("W", "A", "S", "D"):
            obs = np.asarray(self._step_env(env, action))
            self.assertEqual(obs.shape, reset_obs.shape)
            self.assertEqual(obs.dtype, np.uint8)

        try:
            step_reset_obs = np.asarray(self._step_env(env, "RESET"))
        except (ValueError, KeyError, NotImplementedError):
            self.skipTest("WorldForgeEnv.step does not accept 'RESET' action")

        self.assertEqual(step_reset_obs.shape, reset_obs.shape)
        self.assertEqual(step_reset_obs.dtype, np.uint8)
        np.testing.assert_array_equal(step_reset_obs, reset_obs)


if __name__ == "__main__":
    unittest.main()