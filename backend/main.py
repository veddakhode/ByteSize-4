"""FastAPI + aiortc WebRTC signaling server for WorldForge."""

import asyncio
import inspect
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from aiortc import RTCPeerConnection, RTCSessionDescription
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.peer_recovery import PeerRecovery
from backend.video_track import PlayerWorldTrack


# --------------------------------------------------
# Logging and peer storage
# --------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("worldforge.backend")

pcs: set[RTCPeerConnection] = set()
peer_tracks: dict[str, PlayerWorldTrack] = {}
peer_by_pc: dict[RTCPeerConnection, str] = {}
recoveries: dict[RTCPeerConnection, PeerRecovery] = {}
peer_channels: dict[str, list[Any]] = {}


# --------------------------------------------------
# DataChannel traffic limits
# --------------------------------------------------

DATACHANNEL_RATE_PER_SECOND = 60
DATACHANNEL_BURST_LIMIT = 90
DATACHANNEL_MAX_BUFFER_BYTES = 65536


class OfferPayload(BaseModel):
    sdp: str
    type: str


def log_event(
    event: str,
    peer_id: str | None = None,
    **fields: Any,
) -> None:
    """Write structured backend event logs."""

    payload = {
        "event": event,
        "peer_id": peer_id,
        "ts_ms": round(time.time() * 1000, 2),
        **fields,
    }

    logger.info(json.dumps(payload))


# --------------------------------------------------
# Peer cleanup
# --------------------------------------------------

async def cleanup_peer(
    pc: RTCPeerConnection,
    peer_id: str,
    reason: str,
) -> None:
    """Remove a peer and close its connection safely."""

    if pc not in pcs:
        return

    recoveries.pop(pc, None)
    pcs.discard(pc)
    peer_by_pc.pop(pc, None)
    peer_tracks.pop(peer_id, None)
    peer_channels.pop(peer_id, None)

    log_event(
        "peer_cleanup",
        peer_id,
        reason=reason,
        remaining_peers=len(pcs),
    )

    try:
        await pc.close()
    except Exception as exc:
        log_event(
            "peer_cleanup_error",
            peer_id,
            error=str(exc),
        )


# --------------------------------------------------
# DataChannel rate limiter
# --------------------------------------------------

class DataChannelRateLimiter:
    """Limit incoming messages using a token bucket."""

    def __init__(
        self,
        rate: float = DATACHANNEL_RATE_PER_SECOND,
        capacity: int = DATACHANNEL_BURST_LIMIT,
    ):
        if rate <= 0 or capacity < 1:
            raise ValueError("Invalid rate limit settings")

        self.rate = rate
        self.capacity = capacity
        self.tokens = float(capacity)
        self.updated_at = time.monotonic()
        self.dropped = 0

    def allow(self) -> bool:
        """Return whether the next message is allowed."""

        now = time.monotonic()
        elapsed = now - self.updated_at
        self.updated_at = now

        # Refill tokens without exceeding the bucket capacity.
        self.tokens = min(
            self.capacity,
            self.tokens + elapsed * self.rate,
        )

        if self.tokens < 1:
            self.dropped += 1
            return False

        self.tokens -= 1
        return True


# --------------------------------------------------
# DataChannel outgoing backpressure
# --------------------------------------------------

def send_datachannel_message(
    channel: Any | None,
    payload: str,
    peer_id: str,
) -> bool:
    """Send only when the channel is open and has space."""

    if channel is None:
        return False

    if channel.readyState != "open":
        return False

    buffered_bytes = channel.bufferedAmount
    payload_bytes = len(payload.encode("utf-8"))

    # Skip the send if it would exceed the buffer limit.
    if (
        buffered_bytes + payload_bytes
        > DATACHANNEL_MAX_BUFFER_BYTES
    ):
        log_event(
            "datachannel_backpressure",
            peer_id,
            label=channel.label,
            buffered_bytes=buffered_bytes,
        )
        return False

    try:
        channel.send(payload)
        return True

    except Exception as exc:
        log_event(
            "datachannel_send_error",
            peer_id,
            label=channel.label,
            error=str(exc),
        )
        return False


# --------------------------------------------------
# DataChannel message handling
# --------------------------------------------------

async def handle_datachannel_message(
    peer_id: str,
    label: str,
    message: str | bytes,
    channel: Any | None = None,
) -> None:
    """Handle ping, reset and player movement messages."""

    raw = (
        message.decode("utf-8", errors="replace")
        if isinstance(message, bytes)
        else message
    )

    # Parse JSON.
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        log_event(
            "datachannel_invalid_json",
            peer_id,
            label=label,
        )
        return

    if not isinstance(data, dict):
        log_event(
            "datachannel_invalid_payload",
            peer_id,
            label=label,
        )
        return

    # --------------------------------------------------
    # Ping / Pong with outgoing backpressure
    # --------------------------------------------------

    if data.get("type") == "ping":
        ts = data.get("ts")

        if (
            isinstance(ts, (int, float))
            and not isinstance(ts, bool)
        ):
            sent = send_datachannel_message(
                channel,
                json.dumps({
                    "type": "pong",
                    "ts": ts,
                }),
                peer_id,
            )

            if sent:
                log_event(
                    "datachannel_pong",
                    peer_id,
                    ts=ts,
                )

        return

    # --------------------------------------------------
    # Reset command
    # --------------------------------------------------

    raw_command = (
        data.get("action")
        or data.get("key")
        or data.get("type")
        or ""
    )

    if isinstance(raw_command, str):
        command = raw_command.strip().lower()

        if command == "reset":
            track = peer_tracks.get(peer_id)

            if track is None:
                log_event(
                    "datachannel_reset_no_track",
                    peer_id,
                )
                return

            reset_method = getattr(track, "reset", None)

            if reset_method is None:
                log_event(
                    "datachannel_reset_unsupported",
                    peer_id,
                )
                return

            try:
                result = reset_method()

                if inspect.isawaitable(result):
                    await result

                log_event(
                    "datachannel_reset",
                    peer_id,
                )

            except Exception as exc:
                log_event(
                    "datachannel_reset_error",
                    peer_id,
                    error=str(exc),
                )

            return

    # --------------------------------------------------
    # Player movement commands
    # --------------------------------------------------

    raw_action = data.get("action") or data.get("key") or ""
    ts = data.get("ts")
    pressed = data.get("pressed")
    vector = data.get("vector")

    if not isinstance(raw_action, str) or not raw_action.strip():
        log_event(
            "datachannel_invalid_action",
            peer_id,
        )
        return

    if not isinstance(ts, (int, float)) or isinstance(ts, bool):
        log_event(
            "datachannel_invalid_timestamp",
            peer_id,
        )
        return

    if pressed is not None and not isinstance(pressed, bool):
        log_event(
            "datachannel_invalid_pressed",
            peer_id,
        )
        return

    action = raw_action.strip().lower()

    track = peer_tracks.get(peer_id)

    if track is not None:
        try:
            await track.handle_action(
                action,
                pressed=pressed,
            )
        except Exception as exc:
            log_event(
                "datachannel_action_error",
                peer_id,
                action=action,
                error=str(exc),
            )
            return

    log_event(
        "datachannel_action",
        peer_id,
        action=action,
        pressed=pressed,
        vector=vector,
        ts=ts,
    )


# --------------------------------------------------
# FastAPI lifespan
# --------------------------------------------------

@asynccontextmanager
async def lifespan(_: FastAPI):
    """Clean up active peer connections during shutdown."""

    yield

    for pc in list(pcs):
        peer_id = peer_by_pc.get(pc, "server")
        recovery = recoveries.get(pc)

        if recovery is not None:
            await recovery.shutdown()

        await cleanup_peer(
            pc,
            peer_id=peer_id,
            reason="server_shutdown",
        )


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="WorldForge WebRTC Backend",
    version="0.1.0",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
async def health():
    """Check whether the backend is running."""

    return {
        "status": "ok",
        "service": "worldforge-backend",
    }


# --------------------------------------------------
# Statistics endpoint
# --------------------------------------------------

@app.get("/stats")
async def stats():
    """Return backend health and WebRTC peer telemetry."""

    peers = []

    for pc in pcs:
        peer_id = peer_by_pc.get(pc, "unknown")
        channels = peer_channels.get(peer_id, [])
        track = peer_tracks.get(peer_id)

        datachannels = [
            {
                "label": channel.label,
                "state": channel.readyState,
            }
            for channel in channels
        ]

        open_channels = sum(
            1
            for channel in channels
            if channel.readyState == "open"
        )

        if not channels:
            datachannel_status = "not_created"

        elif open_channels > 0:
            datachannel_status = "open"

        elif any(
            channel.readyState == "connecting"
            for channel in channels
        ):
            datachannel_status = "connecting"

        elif any(
            channel.readyState == "closing"
            for channel in channels
        ):
            datachannel_status = "closing"

        elif all(
            channel.readyState == "closed"
            for channel in channels
        ):
            datachannel_status = "closed"

        else:
            datachannel_status = "unknown"

        # Include the latest measured latency for this peer.
        peers.append({
            "peer_id": peer_id,
            "connection_state": pc.connectionState,
            "ice_connection_state": pc.iceConnectionState,
            "datachannel_status": datachannel_status,
            "datachannels": datachannels,
            "action_to_frame_ms": (
                track.action_to_frame_ms
                if track is not None
                else None
            ),
        })

    return {
        "status": "ok",
        "active_peers": len(pcs),
        "open_datachannels": sum(
            1
            for peer in peers
            for channel in peer["datachannels"]
            if channel["state"] == "open"
        ),
        "peers": peers,
    }


# --------------------------------------------------
# WebRTC offer endpoint
# --------------------------------------------------

@app.post("/offer")
async def offer(payload: OfferPayload):
    """Create a WebRTC peer connection and return its answer."""

    peer_id = str(uuid.uuid4())

    pc = RTCPeerConnection()

    pcs.add(pc)
    peer_by_pc[pc] = peer_id

    # Create a five-second peer recovery manager.
    recovery = PeerRecovery(
        pc=pc,
        peer_id=peer_id,
        cleanup=cleanup_peer,
        grace_period=5.0,
    )

    recoveries[pc] = recovery

    # Create the player's video track.
    track = PlayerWorldTrack()

    # Report measured latency as a structured log event.
    def on_latency_measured(latency_ms: float) -> None:
        log_event(
            "action_to_frame_latency",
            peer_id,
            action_to_frame_ms=latency_ms,
            action=track.last_action,
            frame_count=track.frame_count,
        )

    track.on_latency_measured = on_latency_measured

    peer_tracks[peer_id] = track

    log_event(
        "peer_created",
        peer_id,
        active_peers=len(pcs),
    )

    # --------------------------------------------------
    # Connection state changes
    # --------------------------------------------------

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():

        state = pc.connectionState
        was_pending = recovery.pending

        recovery.connection_changed(state)

        log_event(
            "connection_state",
            peer_id,
            state=state,
        )

        if state == "disconnected" and not was_pending:
            log_event(
                "peer_recovery_started",
                peer_id,
                grace_period_seconds=5,
            )

        elif state == "connected" and was_pending:
            log_event(
                "peer_recovered",
                peer_id,
            )

    # --------------------------------------------------
    # DataChannel events
    # --------------------------------------------------

    @pc.on("datachannel")
    def on_datachannel(channel):

        peer_channels.setdefault(
            peer_id,
            [],
        ).append(channel)

        # Each channel has an independent rate limiter.
        rate_limiter = DataChannelRateLimiter()

        log_event(
            "datachannel_created",
            peer_id,
            label=channel.label,
        )

        @channel.on("open")
        def on_channel_open():

            log_event(
                "datachannel_open",
                peer_id,
                label=channel.label,
            )

        @channel.on("close")
        def on_channel_close():

            log_event(
                "datachannel_closed",
                peer_id,
                label=channel.label,
                dropped=rate_limiter.dropped,
            )

        @channel.on("message")
        def on_message(message):

            # Limit traffic before creating an async task.
            if not rate_limiter.allow():

                # Avoid logging every dropped message.
                if (
                    rate_limiter.dropped == 1
                    or rate_limiter.dropped % 100 == 0
                ):
                    log_event(
                        "datachannel_rate_limited",
                        peer_id,
                        label=channel.label,
                        dropped=rate_limiter.dropped,
                    )

                return

            asyncio.create_task(
                handle_datachannel_message(
                    peer_id,
                    channel.label,
                    message,
                    channel,
                )
            )

    # --------------------------------------------------
    # Process WebRTC offer
    # --------------------------------------------------

    try:

        await pc.setRemoteDescription(
            RTCSessionDescription(
                sdp=payload.sdp,
                type=payload.type,
            )
        )

        pc.addTrack(track)

        answer = await pc.createAnswer()

        await pc.setLocalDescription(answer)

        log_event(
            "offer_answer_created",
            peer_id,
        )

        return {
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type,
        }

    except Exception as exc:

        log_event(
            "offer_processing_error",
            peer_id,
            error=str(exc),
        )

        await recovery.shutdown()

        await cleanup_peer(
            pc,
            peer_id=peer_id,
            reason="offer_processing_error",
        )

        raise