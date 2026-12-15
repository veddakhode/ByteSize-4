from contextlib import asynccontextmanager
import asyncio
import json
from typing import Any
import uuid

from aiortc import RTCPeerConnection, RTCSessionDescription
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Use `from video_track import PlayerWorldTrack` if running uvicorn from `backend/`
from backend.video_track import PlayerWorldTrack


class OfferPayload(BaseModel):
    sdp: str
    type: str


pcs: set[RTCPeerConnection] = set()
peer_tracks: dict[str, PlayerWorldTrack] = {}
peer_by_pc: dict[RTCPeerConnection, str] = {}


def log_event(event_name: str, peer_id: str | None = None, **kwargs: Any) -> None:
    print({"event": event_name, "peer_id": peer_id, **kwargs})


async def cleanup_peer(pc: RTCPeerConnection, peer_id: str, reason: str) -> None:
    pcs.discard(pc)
    peer_by_pc.pop(pc, None)
    peer_tracks.pop(peer_id, None)
    log_event("peer_cleanup", peer_id, reason=reason)
    if pc.connectionState != "closed":
        await pc.close()


async def handle_datachannel_message(
    peer_id: str,
    label: str,
    raw: str | bytes,
) -> None:
    raw_text = (
        raw.decode("utf-8", errors="replace")
        if isinstance(raw, bytes)
        else raw
    )

    try:
        data = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError):
        log_event(
            "datachannel_invalid_json",
            peer_id,
            label=label,
            raw_preview=raw_text[:120],
        )
        return

    if not isinstance(data, dict):
        log_event(
            "datachannel_invalid_payload",
            peer_id,
            label=label,
            raw_preview=raw_text[:120],
        )
        return

    raw_cmd = data.get("action") or data.get("key") or data.get("type")
    cmd = raw_cmd.strip().lower() if isinstance(raw_cmd, str) else ""
    ts = data.get("ts")

    if cmd == "reset":
        track = peer_tracks.get(peer_id)
        if track is not None:
            await track.reset()
        log_event(
            "datachannel_reset",
            peer_id,
            label=label,
            ts=ts,
         )
        return

    # Support both frontend key and action fields
    action = data.get("key") or data.get("action")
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
            raw_preview=raw_text[:120],
        )
        return

    action = action.strip().lower()
    pressed = data.get("pressed")
    vector = data.get("vector")

    track = peer_tracks.get(peer_id)
    if track is not None:
        await track.handle_action(action, pressed=pressed)

    log_event(
        "datachannel_action",
        peer_id,
        label=label,
        action=action,
        pressed=pressed,
        vector=vector,
        ts=ts,
    )


# Application shutdown cleanup
@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    for pc in list(pcs):
        peer_id = peer_by_pc.get(pc, "unknown")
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
    peer_by_pc[pc] = peer_id

    disconnect_task: asyncio.Task | None = None

    # Wait five seconds before cleaning up a disconnected peer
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
                disconnect_task = asyncio.create_task(wait_for_recovery())
                log_event(
                    "disconnect_grace_started",
                    peer_id,
                    grace_period_seconds=5,
                )
        elif state == "connected":
            if disconnect_task is not None:
                disconnect_task.cancel()
                disconnect_task = None
            log_event("connection_recovered", peer_id)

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
            asyncio.create_task(
                handle_datachannel_message(
                    peer_id,
                    channel.label,
                    message,
                )
            )

    try:
        await pc.setRemoteDescription(
            RTCSessionDescription(
                sdp=payload.sdp,
                type=payload.type,
            )
        )

        track = PlayerWorldTrack()
        peer_tracks[peer_id] = track
        pc.addTrack(track)

        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
    except Exception:
        await cleanup_peer(pc, peer_id, reason="offer_negotiation_failed")
        raise

    return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}
