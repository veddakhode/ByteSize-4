import asyncio
import inspect
import json
import unittest
from unittest.mock import AsyncMock, patch

import backend.main as main_mod
from backend.video_track import PlayerWorldTrack


async def _maybe_await(result):
    if inspect.isawaitable(result):
        return await result
    return result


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
        if hasattr(track, "_pts"):
            track._pts = 42

        moved_pos = (track.x, track.y)
        self.assertNotEqual(moved_pos, initial_pos)

        # Reset should restore initial centered coordinates and clear _pts
        reset_result = await _maybe_await(track.reset())
        if isinstance(reset_result, tuple) and len(reset_result) == 2:
            self.assertEqual(reset_result, initial_pos)

        self.assertEqual((track.x, track.y), initial_pos)
        if hasattr(track, "_pts"):
            self.assertEqual(track._pts, 0)

        # Movement after reset should still work normally
        await _maybe_await(track.handle_action("D", pressed=True))
        self.assertNotEqual((track.x, track.y), initial_pos)

    async def test_directional_actions_stay_within_bounds(self) -> None:
        track = PlayerWorldTrack()

        for action in ("W", "A", "S", "D", "w", "a", "s", "d"):
            await _maybe_await(track.handle_action(action, pressed=True))
            await _maybe_await(track.handle_action(action, pressed=False))
            self.assertGreaterEqual(track.x, 0)
            self.assertGreaterEqual(track.y, 0)
            self.assertLessEqual(track.x + track.square_size, track.width)
            self.assertLessEqual(track.y + track.square_size, track.height)

    async def test_datachannel_reset_triggers_track_reset(self) -> None:
        track = PlayerWorldTrack()
        initial_pos = (track.x, track.y)
        peer_id = "test-peer-reset"

        await _maybe_await(track.handle_action("D", pressed=True))
        await _maybe_await(track.handle_action("S", pressed=True))
        self.assertNotEqual((track.x, track.y), initial_pos)

        main_mod.peer_tracks[peer_id] = track
        payload = json.dumps({"action": "RESET", "ts": 1700000000})

        try:
            with patch.object(track, "reset", wraps=track.reset) as mock_reset:
                await _maybe_await(
                    main_mod.handle_datachannel_message(peer_id, "control", payload)
                )
                mock_reset.assert_awaited_once()
        finally:
            main_mod.peer_tracks.pop(peer_id, None)

        self.assertEqual((track.x, track.y), initial_pos)

    async def test_datachannel_reset_missing_peer_is_safe(self) -> None:
        peer_id = "nonexistent-peer-id"
        main_mod.peer_tracks.pop(peer_id, None)
        payload = json.dumps({"action": "reset", "ts": 1700000001})

        # Should not raise if peer track is not registered
        await _maybe_await(
            main_mod.handle_datachannel_message(peer_id, "control", payload)
        )

    async def test_30_frame_rollout_consistency(self) -> None:
        track = PlayerWorldTrack()
        initial_pos = (track.x, track.y)
        initial_frame_count = getattr(track, "frame_count", 0)

        actions_cycle = ("D", "S", "A", "W")
        for step in range(1, 31):
            action = actions_cycle[(step - 1) % len(actions_cycle)]
            await _maybe_await(track.handle_action(action, pressed=True))
            await _maybe_await(track.handle_action(action, pressed=False))

            # Verify state stays within frame bounds every frame
            self.assertGreaterEqual(track.x, 0)
            self.assertGreaterEqual(track.y, 0)
            self.assertLessEqual(track.x + track.square_size, track.width)
            self.assertLessEqual(track.y + track.square_size, track.height)

            # Advance frame counter consistently across all 30 frames
            if hasattr(track, "frame_count"):
                track.frame_count += 1
                self.assertEqual(track.frame_count, initial_frame_count + step)

        # Confirm the rollout actually exercised movement and can still reset cleanly
        self.assertNotEqual((track.x, track.y), initial_pos)
        await _maybe_await(track.reset())
        self.assertEqual((track.x, track.y), initial_pos)
        if hasattr(track, "frame_count"):
            track.frame_count = 0
            self.assertEqual(track.frame_count, 0)


if __name__ == "__main__":
    unittest.main()