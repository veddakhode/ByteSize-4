import asyncio

from backend.video_track import PlayerWorldTrack


def test_initial_latency_is_none():
    track = PlayerWorldTrack()

    assert track.action_to_frame_ms is None
    assert track.get_snapshot()["action_to_frame_ms"] is None


def test_action_records_pending_timestamp():
    async def run():
        track = PlayerWorldTrack()

        await track.handle_action("W")

        assert track.last_action == "W"
        assert track._pending_action_ms is not None
        assert track.action_to_frame_ms is None

    asyncio.run(run())


def test_frame_measures_action_latency():
    async def run():
        track = PlayerWorldTrack()

        await track.handle_action("D")
        await track.recv()

        assert track.action_to_frame_ms is not None
        assert track.action_to_frame_ms >= 0
        assert track._pending_action_ms is None

        snapshot = track.get_snapshot()
        metadata = track.get_capture_metadata()

        assert snapshot["action_to_frame_ms"] == (
            track.action_to_frame_ms
        )
        assert metadata["action_to_frame_ms"] == (
            track.action_to_frame_ms
        )

    asyncio.run(run())


def test_released_and_invalid_actions_are_ignored():
    async def run():
        track = PlayerWorldTrack()

        await track.handle_action("W", pressed=False)
        await track.handle_action("INVALID")

        assert track.last_action is None
        assert track._pending_action_ms is None
        assert track.action_to_frame_ms is None

    asyncio.run(run())


def test_reset_clears_latency():
    async def run():
        track = PlayerWorldTrack()

        await track.handle_action("A")
        await track.recv()

        assert track.action_to_frame_ms is not None

        await track.handle_action("S")
        await track.reset()

        assert track.action_to_frame_ms is None
        assert track._pending_action_ms is None
        assert track.last_action == "RESET"

    asyncio.run(run())