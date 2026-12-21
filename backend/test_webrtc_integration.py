from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient

import backend.main as main_mod


def test_health_endpoint():
    with TestClient(main_mod.app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "worldforge-backend",
    }


def test_offer_with_valid_payload(monkeypatch):
    # Create a fake WebRTC peer connection.
    pc = MagicMock()
    pc.on.side_effect = lambda event: lambda callback: callback
    pc.setRemoteDescription = AsyncMock()
    pc.addTrack = MagicMock()

    answer = SimpleNamespace(
        sdp="v=0\r\n",
        type="answer",
    )

    pc.createAnswer = AsyncMock(return_value=answer)

    async def set_local_description(description):
        pc.localDescription = description

    pc.setLocalDescription = AsyncMock(
        side_effect=set_local_description
    )
    pc.close = AsyncMock()

    # Keep the test isolated from real WebRTC connections.
    monkeypatch.setattr(
        main_mod,
        "RTCPeerConnection",
        lambda: pc,
    )
    monkeypatch.setattr(
        main_mod,
        "PlayerWorldTrack",
        MagicMock,
    )
    monkeypatch.setattr(main_mod, "pcs", set())
    monkeypatch.setattr(main_mod, "peer_tracks", {})
    monkeypatch.setattr(main_mod, "peer_by_pc", {})
    monkeypatch.setattr(main_mod, "recoveries", {})
    monkeypatch.setattr(main_mod, "peer_channels", {})

    payload = {
        "sdp": "v=0\r\n",
        "type": "offer",
    }

    with TestClient(main_mod.app) as client:
        response = client.post("/offer", json=payload)

    assert response.status_code == 200

    data = response.json()
    assert data["sdp"] == "v=0\r\n"
    assert data["type"] == "answer"

    pc.setRemoteDescription.assert_awaited_once()
    pc.createAnswer.assert_awaited_once()
    pc.setLocalDescription.assert_awaited_once()


def test_offer_rejects_missing_sdp():
    payload = {
        "type": "offer",
    }

    with TestClient(main_mod.app) as client:
        response = client.post("/offer", json=payload)

    assert response.status_code == 422


def test_offer_rejects_missing_type():
    payload = {
        "sdp": "v=0\r\n",
    }

    with TestClient(main_mod.app) as client:
        response = client.post("/offer", json=payload)

    assert response.status_code == 422


def test_offer_rejects_empty_request():
    with TestClient(main_mod.app) as client:
        response = client.post("/offer", json={})

    assert response.status_code == 422