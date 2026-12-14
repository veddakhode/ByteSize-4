"""Tests for WebRTC peer disconnection recovery."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.peer_recovery import PeerRecovery


@pytest.mark.asyncio
async def test_recovery_cleans_up_after_grace_period():
    pc = MagicMock()
    pc.connectionState = "disconnected"
    cleanup = AsyncMock()

    recovery = PeerRecovery(
        pc,
        "peer-1",
        cleanup,
        grace_period=0.05,
    )

    recovery.connection_changed("disconnected")
    assert recovery.pending

    await asyncio.sleep(0.1)

    cleanup.assert_awaited_once()
    assert not recovery.pending


@pytest.mark.asyncio
async def test_reconnection_cancels_cleanup():
    pc = MagicMock()
    pc.connectionState = "disconnected"
    cleanup = AsyncMock()

    recovery = PeerRecovery(
        pc,
        "peer-2",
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
async def test_failed_or_closed_cleans_up_immediately(state):
    pc = MagicMock()
    pc.connectionState = state
    cleanup = AsyncMock()

    recovery = PeerRecovery(
        pc,
        "peer-3",
        cleanup,
        grace_period=5,
    )

    recovery.connection_changed(state)
    await asyncio.sleep(0)

    cleanup.assert_awaited_once()
    assert not recovery.pending


def test_invalid_grace_period_is_rejected():
    pc = MagicMock()
    cleanup = AsyncMock()

    with pytest.raises(ValueError):
        PeerRecovery(
            pc,
            "peer-4",
            cleanup,
            grace_period=0,
        )