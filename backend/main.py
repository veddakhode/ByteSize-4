"""FastAPI + aiortc WebRTC signaling server for WorldForge."""

import asyncio
import inspect
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from aiortc import (
    RTCPeerConnection,
    RTCSessionDescription,
    VideoStreamTrack,
)
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend import video_track as video_track_module
from backend.peer_recovery import PeerRecovery
from backend.video_track import PlayerWorldTrack


# --------------------------------------------------
# Logging and peer storage
# --------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("worldforge.backend")

pcs: set[RTCPeerConnection] = set()
peer_tracks: dict[str, Any] = {}
peer_by_pc: dict[RTCPeerConnection, str] = {}
recoveries: dict[RTCPeerConnection, PeerRecovery] = {}
peer_channels: dict[str, list[Any]] = {}

peer_modes: dict[str, str] = {}
VALID_MODES = {"neural", "metadata"}


# --------------------------------------------------
# Model status
# --------------------------------------------------

model_status: dict[str, Any] = {
    "loaded": False,
    "model_type": None,
    "device": None,
    "inference_steps": 0,
}


# --------------------------------------------------
# DataChannel traffic limits
# --------------------------------------------------

DATACHANNEL_RATE_PER_SECOND = 60
DATACHANNEL_BURST_LIMIT = 90
DATACHANNEL_MAX_BUFFER_BYTES = 65536


# --------------------------------------------------
# Request model and logging
# --------------------------------------------------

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
# Neural track fallback
# --------------------------------------------------

class FallbackWorldTrack(VideoStreamTrack):
    """Use a neural track and switch to PlayerWorldTrack on failure."""

    def __init__(
        self,
        neural_track: Any,
        peer_id: str | None = None,
    ):
        super().__init__()

        self._active_track = neural_track
        self._fallback_used = False
        self._peer_id = peer_id

    def __getattr__(self, name: str) -> Any:
        """Forward track attributes to the active track."""

        active_track = self.__dict__.get("_active_track")

        if active_track is not None:
            return getattr(active_track, name)

        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        """Forward existing track attributes to the active track."""

        internal_names = {
            "_active_track",
            "_fallback_used",
            "_peer_id",
        }

        if name in internal_names or "_active_track" not in self.__dict__:
            object.__setattr__(self, name, value)
            return

        active_track = self.__dict__["_active_track"]

        if hasattr(active_track, name):
            setattr(active_track, name, value)
        else:
            object.__setattr__(self, name, value)

    def _switch_to_player_track(self, error: Exception) -> None:
        """Replace the failed neural track with the player track."""

        failed_track = self._active_track

        fallback_track = PlayerWorldTrack()

        # Preserve useful player state when available.
        for attribute in (
            "x",
            "y",
            "last_action",
            "last_action_ms",
            "on_latency_measured",
            "on_frame_metadata",
        ):
            if hasattr(failed_track, attribute):
                try:
                    setattr(
                        fallback_track,
                        attribute,
                        getattr(failed_track, attribute),
                    )
                except Exception:
                    pass

        self._active_track = fallback_track
        self._fallback_used = True

        try:
            failed_track.stop()
        except Exception:
            pass

        log_event(
            "neural_track_fallback",
            self._peer_id,
            error=str(error),
            reason="frame_inference_failed",
        )

    async def recv(self):
        """Receive a frame, falling back if neural inference fails."""

        try:
            return await self._active_track.recv()

        except Exception as exc:
            if self._fallback_used:
                raise

            self._switch_to_player_track(exc)

            return await self._active_track.recv()

    def stop(self) -> None:
        """Stop the active track and wrapper."""

        active_track = self.__dict__.get("_active_track")

        if active_track is not None:
            try:
                active_track.stop()
            except Exception:
                pass

        super().stop()


def create_world_track(
    mode: str,
    peer_id: str | None = None,
    **track_kwargs: Any,
) -> Any:
    """
    Create a video track for the requested mode.

    Neural mode uses NeuralWorldTrack when it is available.
    Missing or failing neural implementations automatically
    fall back to PlayerWorldTrack.
    """

    if mode not in VALID_MODES:
        raise ValueError("Mode must be neural or metadata")

    if mode == "metadata":
        return PlayerWorldTrack()

    neural_track_class = getattr(
        video_track_module,
        "NeuralWorldTrack",
        None,
    )

    if neural_track_class is None:
        log_event(
            "neural_track_fallback",
            peer_id,
            reason="neural_track_not_available",
        )
        return PlayerWorldTrack()

    try:
        neural_track = neural_track_class(**track_kwargs)

        log_event(
            "neural_track_created",
            peer_id,
        )

        return FallbackWorldTrack(
            neural_track,
            peer_id=peer_id,
        )

    except Exception as exc:
        log_event(
            "neural_track_fallback",
            peer_id,
            error=str(exc),
            reason="neural_track_initialization_failed",
        )

        return PlayerWorldTrack()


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
    peer_modes.pop(peer_id, None)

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
# Send frame metadata
# --------------------------------------------------

def send_frame_metadata(
    peer_id: str,
    metadata: dict[str, Any],
) -> None:
    """Send frame metadata only when metadata mode is active."""

    if peer_modes.get(peer_id) != "metadata":
        return

    message = json.dumps({
        "type": "frame_metadata",
        "mode": "metadata",
        "data": metadata,
    })

    for channel in peer_channels.get(peer_id, []):
        send_datachannel_message(
            channel,
            message,
            peer_id,
        )


# --------------------------------------------------
# DataChannel message handling
# --------------------------------------------------

async def handle_datachannel_message(
    peer_id: str,
    label: str,
    message: str | bytes,
    channel: Any | None = None,
) -> None:
    """Handle mode, ping, reset and movement messages."""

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

    # --------------------------------------------------
    # Runtime mode switching
    # --------------------------------------------------

    if data.get("type") == "mode":
        requested_mode = data.get("mode")

        if (
            not isinstance(requested_mode, str)
            or requested_mode not in VALID_MODES
        ):
            log_event(
                "datachannel_invalid_mode",
                peer_id,
                requested_mode=requested_mode,
            )

            send_datachannel_message(
                channel,
                json.dumps({
                    "type": "mode_error",
                    "detail": "Mode must be neural or metadata",
                }),
                peer_id,
            )
            return

        peer_modes[peer_id] = requested_mode

        send_datachannel_message(
            channel,
            json.dumps({
                "type": "mode_changed",
                "mode": requested_mode,
            }),
            peer_id,
        )

        log_event(
            "peer_mode_changed",
            peer_id,
            mode=requested_mode,
            source="datachannel",
        )
        return

    # --------------------------------------------------
    # Ping / Pong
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
    """Display startup information and clean up on shutdown."""

    logger.info(
        "\n"
        "============================================\n"
        "          WORLDFORGE BACKEND\n"
        "============================================\n"
        "  Version : 0.1.0\n"
        "  Service : WebRTC Signaling Server\n"
        "  CORS    : %s\n"
        "============================================",
        ", ".join(ALLOWED_ORIGINS),
    )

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
# CORS configuration
# --------------------------------------------------

DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


def load_allowed_origins(env=None):
    """Load allowed CORS origins from the environment."""

    if env is None:
        env = os.environ

    configured_origins = env.get("WORLDFORGE_ORIGINS")

    if not configured_origins:
        return DEFAULT_ALLOWED_ORIGINS.copy()

    origins = [
        origin.strip().rstrip("/")
        for origin in configured_origins.split(",")
        if origin.strip()
    ]

    if not origins:
        return DEFAULT_ALLOWED_ORIGINS.copy()

    if "*" in origins:
        raise ValueError(
            "WORLDFORGE_ORIGINS must not contain wildcard origins."
        )

    return origins


ALLOWED_ORIGINS = load_allowed_origins()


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
    allow_origins=ALLOWED_ORIGINS,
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
# Model status endpoint
# --------------------------------------------------

@app.get("/model/status")
async def get_model_status():
    """Return current model loading and inference status."""

    return {
        "loaded": model_status["loaded"],
        "model_type": model_status["model_type"],
        "device": model_status["device"],
        "inference_steps": model_status["inference_steps"],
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

        peers.append({
            "peer_id": peer_id,
            "connection_state": pc.connectionState,
            "ice_connection_state": pc.iceConnectionState,
            "datachannel_status": datachannel_status,
            "datachannels": datachannels,
            "mode": peer_modes.get(peer_id, "neural"),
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
async def offer(
    payload: OfferPayload,
    mode: str = "neural",
):
    """
    Create a WebRTC connection.

    Neural mode uses NeuralWorldTrack when available,
    with automatic fallback to PlayerWorldTrack.

    Metadata mode uses PlayerWorldTrack and sends
    frame metadata through the DataChannel.
    """

    if mode not in VALID_MODES:
        raise HTTPException(
            status_code=400,
            detail="Mode must be neural or metadata",
        )

    peer_id = str(uuid.uuid4())
    peer_modes[peer_id] = mode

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

    try:
        # Create the requested video track.
        track = create_world_track(
            mode=mode,
            peer_id=peer_id,
        )

        # Register track callbacks.
        track.on_latency_measured = (
            lambda latency: log_event(
                "action_to_frame_latency",
                peer_id,
                latency_ms=latency,
            )
        )

        track.on_frame_metadata = (
            lambda metadata: send_frame_metadata(
                peer_id,
                metadata,
            )
        )

        peer_tracks[peer_id] = track

        log_event(
            "peer_track_created",
            peer_id,
            mode=mode,
            track_type=type(track).__name__,
        )

        # Monitor connection state.
        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            state = pc.connectionState
            was_pending = recovery.pending

            recovery.connection_changed(state)

            log_event(
                "peer_connection_state",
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

        # Handle incoming DataChannels.
        @pc.on("datachannel")
        def on_datachannel(channel):
            @channel.on("open")
            def on_channel_open():
                log_event(
                    "datachannel_open",
                    peer_id,
                    label=channel.label,
                )

                send_datachannel_message(
                    channel,
                    json.dumps({
                        "type": "mode_changed",
                        "mode": peer_modes.get(peer_id, "neural"),
                    }),
                    peer_id,
                )

            @channel.on("close")
            def on_channel_close():
                log_event(
                    "datachannel_closed",
                    peer_id,
                    label=channel.label,
                    dropped=limiter.dropped,
                )
            peer_channels.setdefault(
                peer_id,
                [],
            ).append(channel)

            limiter = DataChannelRateLimiter()

            log_event(
                "datachannel_created",
                peer_id,
                label=channel.label,
            )

            @channel.on("message")
            async def on_message(message):
                if not limiter.allow():
                    log_event(
                        "datachannel_rate_limited",
                        peer_id,
                        label=channel.label,
                        dropped=limiter.dropped,
                    )
                    return

                await handle_datachannel_message(
                    peer_id,
                    channel.label,
                    message,
                    channel,
                )

        # Process the remote WebRTC offer.
        await pc.setRemoteDescription(
            RTCSessionDescription(
                sdp=payload.sdp,
                type=payload.type,
            )
        )

        # Add the video track.
        pc.addTrack(track)

        # Generate and apply the answer.
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        log_event(
            "offer_processed",
            peer_id,
            mode=mode,
        )

        return {
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type,
        }

    except Exception as exc:
        log_event(
            "offer_error",
            peer_id,
            error=str(exc),
        )

        await recovery.shutdown()

        await cleanup_peer(
            pc,
            peer_id=peer_id,
            reason="offer_failed",
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to process WebRTC offer",
        ) from exc