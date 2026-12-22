from types import SimpleNamespace

import pytest

from backend import main


# --------------------------------------------------
# Test 1: Reject excessive incoming messages
# --------------------------------------------------

def test_rate_limiter_rejects_excess_messages():
    limiter = main.DataChannelRateLimiter(
        rate=1,
        capacity=2,
    )

    assert limiter.allow() is True
    assert limiter.allow() is True
    assert limiter.allow() is False
    assert limiter.dropped == 1


# --------------------------------------------------
# Test 2: Refill tokens over time
# --------------------------------------------------

def test_rate_limiter_refills_tokens(monkeypatch):
    clock = [0.0]

    monkeypatch.setattr(
        main,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock[0],
        ),
    )

    limiter = main.DataChannelRateLimiter(
        rate=2,
        capacity=2,
    )

    assert limiter.allow() is True
    assert limiter.allow() is True
    assert limiter.allow() is False

    clock[0] = 0.5

    assert limiter.allow() is True
    assert limiter.allow() is False


# --------------------------------------------------
# Test 3: Reject invalid rate limit settings
# --------------------------------------------------

def test_rate_limiter_rejects_invalid_settings():
    with pytest.raises(ValueError):
        main.DataChannelRateLimiter(rate=0)

    with pytest.raises(ValueError):
        main.DataChannelRateLimiter(capacity=0)


# --------------------------------------------------
# Test 4: Reject a closed DataChannel
# --------------------------------------------------

def test_send_rejects_closed_channel():
    channel = SimpleNamespace(
        readyState="closed",
    )

    assert main.send_datachannel_message(
        channel,
        "hello",
        "test-peer",
    ) is False


# --------------------------------------------------
# Test 5: Reject a missing DataChannel
# --------------------------------------------------

def test_send_rejects_missing_channel():
    assert main.send_datachannel_message(
        None,
        "hello",
        "test-peer",
    ) is False


# --------------------------------------------------
# Test 6: Reject messages when buffer is full
# --------------------------------------------------

def test_send_respects_buffer_limit():
    sent = []

    channel = SimpleNamespace(
        label="test-channel",
        readyState="open",
        bufferedAmount=main.DATACHANNEL_MAX_BUFFER_BYTES,
        send=sent.append,
    )

    assert main.send_datachannel_message(
        channel,
        "hello",
        "test-peer",
    ) is False

    assert sent == []


# --------------------------------------------------
# Test 7: Send when buffer has available space
# --------------------------------------------------

def test_send_accepts_message_with_available_space():
    sent = []

    channel = SimpleNamespace(
        label="test-channel",
        readyState="open",
        bufferedAmount=0,
        send=sent.append,
    )

    assert main.send_datachannel_message(
        channel,
        "hello",
        "test-peer",
    ) is True

    assert sent == ["hello"]