import json
from unittest.mock import MagicMock

import pytest

import backend.main as main_mod


@pytest.mark.asyncio
async def test_ping_sends_pong_with_same_timestamp():
    channel = MagicMock()
    channel.readyState = "open"
    channel.bufferedAmount = 0
    channel.label = "control"

    timestamp = 1234.5
    message = json.dumps({
        "type": "ping",
        "ts": timestamp,
    })

    await main_mod.handle_datachannel_message(
        "test-peer",
        "control",
        message,
        channel,
    )

    channel.send.assert_called_once()

    response = json.loads(channel.send.call_args.args[0])

    assert response == {
        "type": "pong",
        "ts": timestamp,
    }


@pytest.mark.asyncio
async def test_ping_does_not_send_when_channel_is_closed():
    channel = MagicMock()
    channel.readyState = "closed"

    message = json.dumps({
        "type": "ping",
        "ts": 1234,
    })

    await main_mod.handle_datachannel_message(
        "test-peer",
        "control",
        message,
        channel,
    )

    channel.send.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("timestamp", [None, "1234", True])
async def test_ping_rejects_invalid_timestamp(timestamp):
    channel = MagicMock()
    channel.readyState = "open"

    message = json.dumps({
        "type": "ping",
        "ts": timestamp,
    })

    await main_mod.handle_datachannel_message(
        "test-peer",
        "control",
        message,
        channel,
    )

    channel.send.assert_not_called()


@pytest.mark.asyncio
async def test_invalid_json_does_not_crash():
    channel = MagicMock()
    channel.readyState = "open"

    await main_mod.handle_datachannel_message(
        "test-peer",
        "control",
        "{invalid json",
        channel,
    )

    channel.send.assert_not_called()