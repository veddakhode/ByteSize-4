import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import backend.main as main_mod
from backend.peer_recovery import PeerRecovery


@pytest.fixture
def client():
    return TestClient(main_mod.app)


# --------------------------------------------------
# Stats endpoint tests
# --------------------------------------------------

def test_stats_without_peers(client):
    with (
        patch.object(main_mod, "pcs", set()),
        patch.object(main_mod, "peer_by_pc", {}),
        patch.object(main_mod, "peer_channels", {}),
    ):
        response = client.get("/stats")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert data["active_peers"] == 0
    assert data["open_datachannels"] == 0
    assert data["peers"] == []


def test_stats_with_open_datachannel(client):
    pc = MagicMock()
    pc.connectionState = "connected"
    pc.iceConnectionState = "completed"

    channel = MagicMock()
    channel.label = "control"
    channel.readyState = "open"

    with (
        patch.object(main_mod, "pcs", {pc}),
        patch.object(main_mod, "peer_by_pc", {pc: "peer-test"}),
        patch.object(
            main_mod,
            "peer_channels",
            {"peer-test": [channel]},
        ),
    ):
        response = client.get("/stats")

    assert response.status_code == 200

    data = response.json()

    assert data["active_peers"] == 1
    assert data["open_datachannels"] == 1
    assert data["peers"][0]["peer_id"] == "peer-test"
    assert data["peers"][0]["datachannel_status"] == "open"
    assert data["peers"][0]["datachannels"][0]["label"] == "control"


def test_stats_with_closed_datachannel(client):
    pc = MagicMock()
    pc.connectionState = "connected"
    pc.iceConnectionState = "completed"

    channel = MagicMock()
    channel.label = "control"
    channel.readyState = "closed"

    with (
        patch.object(main_mod, "pcs", {pc}),
        patch.object(main_mod, "peer_by_pc", {pc: "peer-closed"}),
        patch.object(
            main_mod,
            "peer_channels",
            {"peer-closed": [channel]},
        ),
    ):
        response = client.get("/stats")

    assert response.status_code == 200

    data = response.json()

    assert data["open_datachannels"] == 0
    assert data["peers"][0]["datachannel_status"] == "closed"


# --------------------------------------------------
# Peer recovery tests
# --------------------------------------------------

@pytest.mark.asyncio
async def test_recovery_cleanup_after_disconnect():
    pc = MagicMock()
    pc.connectionState = "disconnected"
    cleanup = AsyncMock()

    recovery = PeerRecovery(
        pc,
        "peer-test",
        cleanup,
        grace_period=0.05,
    )

    recovery.connection_changed("disconnected")

    assert recovery.pending

    await asyncio.sleep(0.1)

    cleanup.assert_awaited_once()
    assert not recovery.pending


@pytest.mark.asyncio
async def test_reconnection_cancels_recovery():
    pc = MagicMock()
    pc.connectionState = "disconnected"
    cleanup = AsyncMock()

    recovery = PeerRecovery(
        pc,
        "peer-test",
        cleanup,
        grace_period=0.2,
    )

    recovery.connection_changed("disconnected")
    recovery.connection_changed("connected")

    pc.connectionState = "connected"

    await asyncio.sleep(0.25)

    cleanup.assert_not_awaited()
    assert not recovery.pending


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["failed", "closed"])
async def test_failed_or_closed_peer_cleanup(state):
    pc = MagicMock()
    pc.connectionState = state
    cleanup = AsyncMock()

    recovery = PeerRecovery(
        pc,
        "peer-test",
        cleanup,
        grace_period=5,
    )

    recovery.connection_changed(state)

    await asyncio.sleep(0)

    cleanup.assert_awaited_once()
    assert not recovery.pending


@pytest.mark.asyncio
async def test_shutdown_cancels_pending_recovery():
    pc = MagicMock()
    pc.connectionState = "disconnected"
    cleanup = AsyncMock()

    recovery = PeerRecovery(
        pc,
        "peer-test",
        cleanup,
        grace_period=5,
    )

    recovery.connection_changed("disconnected")

    assert recovery.pending

    await recovery.shutdown()

    cleanup.assert_not_awaited()
    assert not recovery.pending


# --------------------------------------------------
# Model status endpoint tests
# --------------------------------------------------

def test_model_status_when_model_is_not_loaded(client):
    expected_status = {
        "loaded": False,
        "model_type": None,
        "device": None,
        "inference_steps": 0,
    }

    with patch.dict(
        main_mod.model_status,
        expected_status,
        clear=True,
    ):
        response = client.get("/model/status")

    assert response.status_code == 200
    assert response.json() == expected_status


@pytest.mark.parametrize(
    "model_type,device,inference_steps",
    [
        ("DiT", "cpu", 20),
        ("DiT", "cuda", 20),
    ],
)
def test_model_status_when_model_is_loaded(
    client,
    model_type,
    device,
    inference_steps,
):
    expected_status = {
        "loaded": True,
        "model_type": model_type,
        "device": device,
        "inference_steps": inference_steps,
    }

    with patch.dict(
        main_mod.model_status,
        expected_status,
        clear=True,
    ):
        response = client.get("/model/status")

    assert response.status_code == 200
    assert response.json() == expected_status
    # --------------------------------------------------
# Neural track fallback tests
# --------------------------------------------------

def test_missing_neural_track_uses_player_fallback(monkeypatch):
    monkeypatch.setattr(
        main_mod.video_track_module,
        "NeuralWorldTrack",
        None,
        raising=False,
    )

    track = main_mod.create_world_track("neural")

    assert isinstance(track, main_mod.PlayerWorldTrack)


def test_neural_initialization_failure_uses_player_fallback(
    monkeypatch,
):
    class FailingNeuralTrack:
        def __init__(self):
            raise RuntimeError("Model initialization failed")

    monkeypatch.setattr(
        main_mod.video_track_module,
        "NeuralWorldTrack",
        FailingNeuralTrack,
        raising=False,
    )

    track = main_mod.create_world_track("neural")

    assert isinstance(track, main_mod.PlayerWorldTrack)


@pytest.mark.asyncio
async def test_neural_inference_failure_uses_player_fallback(
    monkeypatch,
):
    class FailingNeuralTrack:
        def __init__(self):
            self.stopped = False

        async def recv(self):
            raise RuntimeError("Neural inference failed")

        def stop(self):
            self.stopped = True

    neural_track = FailingNeuralTrack()

    monkeypatch.setattr(
        main_mod.video_track_module,
        "NeuralWorldTrack",
        FailingNeuralTrack,
        raising=False,
    )

    track = main_mod.create_world_track("neural")

    # Replace the created neural track with our controlled failing track.
    track._active_track = neural_track

    frame = await track.recv()

    assert frame is not None
    assert track._fallback_used is True
    assert isinstance(
        track._active_track,
        main_mod.PlayerWorldTrack,
    )
    assert neural_track.stopped is True

    track.stop()


def test_metadata_mode_uses_player_track():
    track = main_mod.create_world_track("metadata")

    assert isinstance(track, main_mod.PlayerWorldTrack)
    # --------------------------------------------------
# Additional HTTP diagnostics and fallback tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "channel_state, expected_status",
    [
        ("connecting", "connecting"),
        ("closing", "closing"),
    ],
)
def test_stats_reports_datachannel_transition_states(
    client,
    channel_state,
    expected_status,
):
    pc = MagicMock()
    pc.connectionState = "connected"
    pc.iceConnectionState = "completed"

    channel = MagicMock()
    channel.label = "control"
    channel.readyState = channel_state

    with (
        patch.object(main_mod, "pcs", {pc}),
        patch.object(main_mod, "peer_by_pc", {pc: "peer-transition"}),
        patch.object(
            main_mod,
            "peer_channels",
            {"peer-transition": [channel]},
        ),
        patch.object(main_mod, "peer_tracks", {}),
    ):
        response = client.get("/stats")

    assert response.status_code == 200

    data = response.json()
    assert data["peers"][0]["datachannel_status"] == expected_status
    assert data["open_datachannels"] == 0


def test_stats_uses_defaults_when_peer_diagnostics_are_missing(client):
    pc = MagicMock()
    pc.connectionState = "disconnected"
    pc.iceConnectionState = "disconnected"

    with (
        patch.object(main_mod, "pcs", {pc}),
        patch.object(main_mod, "peer_by_pc", {}),
        patch.object(main_mod, "peer_channels", {}),
        patch.object(main_mod, "peer_tracks", {}),
        patch.object(main_mod, "peer_modes", {}),
    ):
        response = client.get("/stats")

    assert response.status_code == 200

    peer = response.json()["peers"][0]

    assert peer["peer_id"] == "unknown"
    assert peer["datachannel_status"] == "not_created"
    assert peer["mode"] == "neural"
    assert peer["action_to_frame_ms"] is None


def test_stats_reports_action_to_frame_latency(client):
    pc = MagicMock()
    pc.connectionState = "connected"
    pc.iceConnectionState = "completed"

    track = MagicMock()
    track.action_to_frame_ms = 12.5

    with (
        patch.object(main_mod, "pcs", {pc}),
        patch.object(main_mod, "peer_by_pc", {pc: "peer-latency"}),
        patch.object(main_mod, "peer_channels", {}),
        patch.object(
            main_mod,
            "peer_tracks",
            {"peer-latency": track},
        ),
        patch.object(
            main_mod,
            "peer_modes",
            {"peer-latency": "metadata"},
        ),
    ):
        response = client.get("/stats")

    assert response.status_code == 200

    peer = response.json()["peers"][0]

    assert peer["mode"] == "metadata"
    assert peer["action_to_frame_ms"] == 12.5
