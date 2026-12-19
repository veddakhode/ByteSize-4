"""FastAPI + aiortc WebRTC signaling server for WorldForge."""

import asyncio
from contextlib import asynccontextmanager
import inspect
import json
import logging
import os
from typing import Any
import uuid

from aiortc import RTCPeerConnection, RTCSessionDescription
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.peer_recovery import PeerRecovery
from backend.video_track import PlayerWorldTrack

logger = logging.getLogger("worldforge.backend")

# Active WebRTC state registries
pcs: set[RTCPeerConnection] = set()
peer_by_pc: dict[RTCPeerConnection, str] = {}
peer_tracks: dict[str, PlayerWorldTrack] = {}
peer_channels: dict[str, list[Any]] = {}
recoveries: dict[RTCPeerConnection, PeerRecovery] = {}


class OfferPayload(BaseModel):
    sdp: str
    type: str


def log_event(event: str, peer_id: str, **fields: Any) -> None:
    payload = {"event": event, "peer_id": peer_id, **fields}
    logger.info(json.dumps(payload, default=str))


async def cleanup_peer(
    pc: RTCPeerConnection,
    peer_id: str,
    reason: str = "closed",
) -> None:
    pcs.discard(pc)
    peer_by_pc.pop(pc, None)
    recoveries.pop(pc, None)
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


def _build_track_snapshot(track: Any) -> dict[str, Any] | None:
    """Safely extract get_snapshot() from a WorldTrack / PlayerWorldTrack instance."""
    if track is None:
        return None
    get_snapshot = getattr(track, "get_snapshot", None)
    if callable(get_snapshot):
        return get_snapshot()
    return {
        "position": {"x": getattr(track, "x", 0), "y": getattr(track, "y", 0)},
        "last_action": getattr(track, "last_action", None),
        "last_action_ms": getattr(track, "last_action_ms", None),
        "frame_count": getattr(track, "frame_count", 0),
    }


# ---------------------------------------------------------------------------
# DataChannel message handling
# ---------------------------------------------------------------------------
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

    # -----------------------------------------------------------------------
    # Ping / Pong
    # -----------------------------------------------------------------------
    if data.get("type") == "ping":
        ts = data.get("ts")
        if (
            isinstance(ts, (int, float))
            and not isinstance(ts, bool)
            and channel is not None
            and channel.readyState == "open"
        ):
            channel.send(
                json.dumps({
                    "type": "pong",
                    "ts": ts,
                })
            )
            log_event(
                "datachannel_pong",
                peer_id,
                ts=ts,
            )
        return

    # -----------------------------------------------------------------------
    # Reset command
    # -----------------------------------------------------------------------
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

    # -----------------------------------------------------------------------
    # Player movement commands
    # -----------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# FastAPI lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_: FastAPI):
    """Clean up active peer connections during server shutdown."""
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


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    """Check whether the backend is running."""
    return {
        "status": "ok",
        "service": "worldforge-backend",
    }


# ---------------------------------------------------------------------------
# World snapshot debugging endpoint (Dec 19 / Day 11)
# ---------------------------------------------------------------------------
@app.get("/world/snapshot")
async def world_snapshot(peer_id: str | None = None):
    """Return current WorldTrack / PlayerWorldTrack debugging snapshot(s)."""
    if peer_id is not None:
        track = peer_tracks.get(peer_id)
        if track is None:
            return {
                "status": "not_found",
                "peer_id": peer_id,
                "snapshot": None,
            }
        return {
            "status": "ok",
            "peer_id": peer_id,
            "snapshot": _build_track_snapshot(track),
        }

    snapshots = {
        pid: _build_track_snapshot(track)
        for pid, track in peer_tracks.items()
    }
    latest_peer_id = next(reversed(peer_tracks), None)
    return {
        "status": "ok" if snapshots else "idle",
        "active_tracks": len(snapshots),
        "latest_peer_id": latest_peer_id,
        "snapshot": snapshots.get(latest_peer_id) if latest_peer_id else None,
        "peers": snapshots,
    }


# ---------------------------------------------------------------------------
# Statistics endpoint
# ---------------------------------------------------------------------------
@app.get("/stats")
async def stats():
    """Return backend health, WebRTC peer telemetry, and track snapshots."""
    peers = []
    world_snapshots: dict[str, Any] = {}

    for pc in pcs:
        peer_id = peer_by_pc.get(pc, "unknown")
        channels = peer_channels.get(peer_id, [])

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

        snapshot = _build_track_snapshot(peer_tracks.get(peer_id))
        world_snapshots[peer_id] = snapshot

        peers.append({
            "peer_id": peer_id,
            "connection_state": pc.connectionState,
            "ice_connection_state": pc.iceConnectionState,
            "datachannel_status": datachannel_status,
            "datachannels": datachannels,
            "world_snapshot": snapshot,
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
        "world_snapshots": world_snapshots,
    }


# ---------------------------------------------------------------------------
# WebRTC offer endpoint
# ---------------------------------------------------------------------------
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
    peer_tracks[peer_id] = track

    log_event(
        "peer_created",
        peer_id,
        active_peers=len(pcs),
    )

    # -----------------------------------------------------------------------
    # Connection state changes
    # -----------------------------------------------------------------------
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

    # -----------------------------------------------------------------------
    # DataChannel events
    # -----------------------------------------------------------------------
    @pc.on("datachannel")
    def on_datachannel(channel):
        peer_channels.setdefault(
            peer_id,
            [],
        ).append(channel)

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
            )

        @channel.on("message")
        def on_message(message):
            asyncio.create_task(
                handle_datachannel_message(
                    peer_id,
                    channel.label,
                    message,
                    channel,
                )
            )

    # -----------------------------------------------------------------------
    # Process WebRTC offer
    # -----------------------------------------------------------------------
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=True,
    )