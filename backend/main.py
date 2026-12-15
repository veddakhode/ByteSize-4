"""FastAPI + aiortc WebRTC signaling server for WorldForge."""

import asyncio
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


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("worldforge.backend")

pcs: set[RTCPeerConnection] = set()
peer_tracks: dict[str, PlayerWorldTrack] = {}
peer_by_pc: dict[RTCPeerConnection, str] = {}
recoveries: dict[RTCPeerConnection, PeerRecovery] = {}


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

    log_event(
        "peer_cleanup",
        peer_id,
        reason=reason,
        remaining_peers=len(pcs),
    )

    try:
        await pc.close()
    except Exception as exc:
        log_event("peer_cleanup_error", peer_id, error=str(exc))


async def handle_datachannel_message(
    peer_id: str,
    label: str,
    message: str | bytes,
    channel: Any,
) -> None:
    """Handle ping messages and route player actions."""
    raw = (
        message.decode("utf-8", errors="replace")
        if isinstance(message, bytes)
        else message
    )

    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        log_event("datachannel_invalid_json", peer_id, label=label)
        return

    if not isinstance(data, dict):
        log_event("datachannel_invalid_payload", peer_id, label=label)
        return

    # Reply to ping messages with the same timestamp.
    if data.get("type") == "ping":
        ts = data.get("ts")

        if (
            isinstance(ts, (int, float))
            and not isinstance(ts, bool)
            and channel.readyState == "open"
        ):
            channel.send(json.dumps({"type": "pong", "ts": ts}))
            log_event("datachannel_pong", peer_id, ts=ts)

        return

    # Accept either "key" or "action" from the frontend.
    raw_action = data.get("action") or data.get("key") or ""
    ts = data.get("ts")
    pressed = data.get("pressed")
    vector = data.get("vector")

    if not isinstance(raw_action, str) or not raw_action.strip():
        log_event("datachannel_invalid_action", peer_id)
        return

    if not isinstance(ts, (int, float)) or isinstance(ts, bool):
        log_event("datachannel_invalid_timestamp", peer_id)
        return

    if pressed is not None and not isinstance(pressed, bool):
        log_event("datachannel_invalid_pressed", peer_id)
        return

    action = raw_action.strip().lower()
    track = peer_tracks.get(peer_id)

    if track is not None:
        await track.handle_action(action, pressed=pressed)

    log_event(
        "datachannel_action",
        peer_id,
        action=action,
        pressed=pressed,
        vector=vector,
        ts=ts,
    )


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


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "worldforge-backend",
    }


@app.get("/stats")
async def stats():
    """Return basic backend peer telemetry."""
    return {
        "active_peers": len(pcs),
    }


@app.post("/offer")
async def offer(payload: OfferPayload):
    """Create a WebRTC peer connection and return its answer."""
    peer_id = str(uuid.uuid4())
    pc = RTCPeerConnection()

    pcs.add(pc)
    peer_by_pc[pc] = peer_id

    recovery = PeerRecovery(
        pc=pc,
        peer_id=peer_id,
        cleanup=cleanup_peer,
        grace_period=5.0,
    )
    recoveries[pc] = recovery

    track = PlayerWorldTrack()
    peer_tracks[peer_id] = track

    log_event("peer_created", peer_id, active_peers=len(pcs))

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
            log_event("peer_recovered", peer_id)

    @pc.on("datachannel")
    def on_datachannel(channel):
        log_event(
            "datachannel_opened",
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

        log_event("offer_answer_created", peer_id)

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