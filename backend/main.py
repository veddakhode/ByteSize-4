"""FastAPI + aiortc WebRTC signaling server for WorldForge."""

import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from aiortc import RTCPeerConnection, RTCSessionDescription

from video_track import DummyWorldTrack


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("worldforge.backend")

pcs: set[RTCPeerConnection] = set()


class OfferPayload(BaseModel):
    sdp: str
    type: str


def handle_datachannel_message(message, channel_label: str) -> None:
    """Handle keyboard action messages received from the frontend."""

    try:
        data = json.loads(message)
    except (json.JSONDecodeError, TypeError, UnicodeDecodeError):
        logger.warning("Invalid JSON received on channel %s", channel_label)
        return

    if not isinstance(data, dict):
        logger.warning("Expected a JSON object on channel %s", channel_label)
        return

    # Accept either 'key' or 'action' from the frontend.
    action = data.get("key") or data.get("action")

    if not isinstance(action, str):
        logger.warning("Missing or invalid action received")
        return

    action = action.strip()

    if not action:
        logger.warning("Empty action received")
        return

    # Validate the timestamp if provided.
    ts = data.get("ts")

    if "ts" in data and (
        not isinstance(ts, (int, float)) or isinstance(ts, bool)
    ):
        logger.warning("Invalid timestamp received")
        return

    pressed = data.get("pressed")
    vector = data.get("vector")

    logger.info(
        "Action received | channel=%s | action=%s | pressed=%s | vector=%s | ts=%s",
        channel_label,
        action,
        pressed,
        vector,
        ts,
    )


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    for pc in list(pcs):
        await pc.close()
    pcs.clear()


app = FastAPI(
    title="WorldForge WebRTC Backend",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "worldforge-backend"}


@app.post("/offer")
async def offer(payload: OfferPayload) -> dict[str, str]:
    pc = RTCPeerConnection()
    pcs.add(pc)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange() -> None:
        logger.info("WebRTC connection state: %s", pc.connectionState)

        if pc.connectionState in ("failed", "closed", "disconnected"):
            await pc.close()
            pcs.discard(pc)

    @pc.on("datachannel")
    def on_datachannel(channel) -> None:
        logger.info("DataChannel opened: %s", channel.label)

        @channel.on("message")
        def on_message(message) -> None:
            handle_datachannel_message(message, channel.label)

    await pc.setRemoteDescription(
        RTCSessionDescription(sdp=payload.sdp, type=payload.type)
    )

    pc.addTrack(DummyWorldTrack())

    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return {
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type,
    }