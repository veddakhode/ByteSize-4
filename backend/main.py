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

from backend.video_track import DummyWorldTrack


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("worldforge.backend")

pcs: set[RTCPeerConnection] = set()


class OfferPayload(BaseModel):
    sdp: str
    type: str


# Structured logging helper
def log_event(event: str, peer_id: str, **fields: Any) -> None:
    payload = {
        "event": event,
        "peer_id": peer_id,
        "ts_ms": round(time.time() * 1000, 2),
        **fields,
    }
    logger.info(json.dumps(payload))


# Cleanly close and remove a peer connection
async def cleanup_peer(
    pc: RTCPeerConnection,
    peer_id: str,
    reason: str,
) -> None:
    if pc not in pcs:
        return

    pcs.discard(pc)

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


# Handle incoming DataChannel messages
def handle_datachannel_message(
    peer_id: str,
    label: str,
    message: str | bytes,
    channel: Any,
) -> None:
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
            raw_preview=str(raw)[:120],
        )
        return

    if not isinstance(data, dict):
        log_event(
            "datachannel_invalid_payload",
            peer_id,
            label=label,
            raw_preview=str(raw)[:120],
        )
        return

    # Reply to ping messages with the same timestamp.
    if data.get("type") == "ping":
        ts = data.get("ts")

        if (
            isinstance(ts, (int, float))
            and not isinstance(ts, bool)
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
                label=label,
                ts=ts,
            )
        return

    # Support both frontend key and action fields.
    action = data.get("key") or data.get("action")
    ts = data.get("ts")

    if (
        not isinstance(action, str)
        or not action.strip()
        or not isinstance(ts, (int, float))
        or isinstance(ts, bool)
    ):
        log_event(
            "datachannel_invalid_payload",
            peer_id,
            label=label,
            raw_preview=str(raw)[:120],
        )
        return

    log_event(
        "datachannel_action",
        peer_id,
        label=label,
        action=action.strip(),
        pressed=data.get("pressed"),
        vector=data.get("vector"),
        ts=ts,
    )


# Application shutdown cleanup
@asynccontextmanager
async def lifespan(_: FastAPI):
    yield

    for pc in list(pcs):
        await cleanup_peer(
            pc,
            peer_id="server",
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
async def health() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "worldforge-backend",
    }


@app.post("/offer")
async def offer(payload: OfferPayload) -> dict[str, str]:
    peer_id = str(uuid.uuid4())[:8]

    pc = RTCPeerConnection()
    pcs.add(pc)

    disconnect_task: asyncio.Task | None = None

    # Wait five seconds before cleaning up a disconnected peer.
    async def wait_for_recovery() -> None:
        await asyncio.sleep(5)

        if pc.connectionState == "disconnected" and pc in pcs:
            await cleanup_peer(
                pc,
                peer_id,
                reason="connectionState=disconnected_timeout",
            )

    @pc.on("connectionstatechange")
    async def on_connectionstatechange() -> None:
        nonlocal disconnect_task

        state = pc.connectionState

        log_event(
            "connection_state",
            peer_id,
            state=state,
        )

        if state in ("failed", "closed"):
            if disconnect_task is not None:
                disconnect_task.cancel()
                disconnect_task = None

            await cleanup_peer(
                pc,
                peer_id,
                reason=f"connectionState={state}",
            )

        elif state == "disconnected":
            if disconnect_task is None or disconnect_task.done():
                disconnect_task = asyncio.create_task(
                    wait_for_recovery()
                )

                log_event(
                    "disconnect_grace_started",
                    peer_id,
                    grace_period_seconds=5,
                )

        elif state == "connected":
            if disconnect_task is not None:
                disconnect_task.cancel()
                disconnect_task = None

                log_event(
                    "connection_recovered",
                    peer_id,
                )

    # Handle WebRTC DataChannel connections.
    @pc.on("datachannel")
    def on_datachannel(channel) -> None:
        log_event(
            "datachannel_open",
            peer_id,
            label=channel.label,
        )

        @channel.on("close")
        def on_channel_close() -> None:
            log_event(
                "datachannel_close",
                peer_id,
                label=channel.label,
            )

        @channel.on("message")
        def on_message(message: str | bytes) -> None:
            handle_datachannel_message(
                peer_id,
                channel.label,
                message,
                channel,
            )

    try:
        await pc.setRemoteDescription(
            RTCSessionDescription(
                sdp=payload.sdp,
                type=payload.type,
            )
        )

        pc.addTrack(DummyWorldTrack())

        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        return {
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type,
        }

    except Exception:
        if disconnect_task is not None:
            disconnect_task.cancel()

        await cleanup_peer(
            pc,
            peer_id,
            reason="offer_processing_error",
        )
        raise