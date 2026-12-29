import { useCallback, useEffect, useRef, useState } from "react";

const BACKEND_URL = "http://localhost:8000";

/**
 * Manages the WebRTC peer connection, video stream, and action DataChannel.
 * Tracks connection state, ICE state, and rendered canvas FPS.
 */
export function useWebRTC({ canvasRef, videoRef }) {
  const pcRef = useRef(null);
  const channelRef = useRef(null);
  const rafRef = useRef(null);
  const fpsCounterRef = useRef({ frames: 0, lastSample: performance.now() });

  const [status, setStatus] = useState("disconnected");
  const [iceState, setIceState] = useState("new");
  const [channelReady, setChannelReady] = useState(false);
  const [fps, setFps] = useState(0);
  const [paused, setPaused] = useState(false);
  const pausedRef = useRef(false);
  const [latencyMs, setLatencyMs] = useState(null);
  const [backendOnline, setBackendOnline] = useState(null);
  const [backendStats, setBackendStats] = useState({
    activePeers: 0,
    openDatachannels: 0,
  });
  const [modelStatus, setModelStatus] = useState({
    loaded: false,
    device: "cpu",
    steps: 0,
  });
  const [error, setError] = useState("");
  const [retryCount, setRetryCount] = useState(0);

  const stopStream = useCallback(() => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (channelRef.current) {
      channelRef.current.close();
      channelRef.current = null;
    }
    if (pcRef.current) {
      pcRef.current.close();
      pcRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    fpsCounterRef.current = { frames: 0, lastSample: performance.now() };
    setFps(0);
    setPaused(false);
    pausedRef.current = false;
    setLatencyMs(null);
    setChannelReady(false);
    setIceState("closed");
    setStatus("disconnected");
  }, [videoRef]);

  const fetchBackendStats = useCallback(async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/stats`);
      if (!res.ok) return null;
      const data = await res.json();
      const next = {
        activePeers: data.active_peers ?? 0,
        openDatachannels: data.open_datachannels ?? 0,
      };
      setBackendStats(next);
      return next;
    } catch {
      return null;
    }
  }, []);

  const fetchModelStatus = useCallback(async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/model/status`);
      if (!res.ok) return null;
      const data = await res.json();
      const next = {
        loaded: Boolean(data.loaded),
        device: data.device || "cpu",
        steps: data.steps ?? data.inference_steps ?? 0,
      };
      setModelStatus(next);
      return next;
    } catch {
      return null;
    }
  }, []);

  const checkBackendHealth = useCallback(async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/health`);
      setBackendOnline(res.ok);
      if (res.ok) {
        fetchBackendStats();
        fetchModelStatus();
      }
      return res.ok;
    } catch {
      setBackendOnline(false);
      return false;
    }
  }, [fetchBackendStats, fetchModelStatus]);

  useEffect(() => {
    checkBackendHealth();
    return stopStream;
  }, [checkBackendHealth, stopStream]);

  const drawLoop = useCallback(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;

    if (video && canvas && video.readyState >= 2 && !pausedRef.current) {
      const ctx = canvas.getContext("2d");
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      const now = performance.now();
      const counter = fpsCounterRef.current;
      counter.frames += 1;
      const elapsed = now - counter.lastSample;
      if (elapsed >= 500) {
        setFps(Math.round((counter.frames * 1000) / elapsed));
        counter.frames = 0;
        counter.lastSample = now;
      }
    }

    rafRef.current = requestAnimationFrame(drawLoop);
  }, [canvasRef, videoRef]);

  const connect = useCallback(async () => {
    setError("");
    setStatus("connecting");
    setIceState("new");

    try {
      const pc = new RTCPeerConnection();
      pcRef.current = pc;

      const channel = pc.createDataChannel("actions", {
        ordered: false,
        maxRetransmits: 0,
      });
      channel.onopen = () => setChannelReady(true);
      channel.onclose = () => setChannelReady(false);
      channel.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data);
          if (msg?.type === "pong" && typeof msg.ts === "number") {
            setLatencyMs(Math.max(0, Math.round(performance.now() - msg.ts)));
          }
        } catch {
          // Ignore non-JSON messages
        }
      };
      channelRef.current = channel;
      pc.addTransceiver("video", { direction: "recvonly" });

      pc.ontrack = (event) => {
        const video = videoRef.current;
        if (video && event.streams[0]) {
          video.srcObject = event.streams[0];
          video.play().catch(() => {});
          if (!rafRef.current) {
            fpsCounterRef.current = { frames: 0, lastSample: performance.now() };
            rafRef.current = requestAnimationFrame(drawLoop);
          }
        }
      };

      pc.onconnectionstatechange = () => {
        setStatus(pc.connectionState);
        if (pc.connectionState === "connected") {
          setError("");
          setRetryCount(0);
        }
      };

      pc.oniceconnectionstatechange = () => {
        setIceState(pc.iceConnectionState);
      };

      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);

      const response = await fetch(`${BACKEND_URL}/offer`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sdp: pc.localDescription.sdp,
          type: pc.localDescription.type,
        }),
      });

      if (!response.ok) {
        throw new Error(`Signaling failed (${response.status})`);
      }

      const answer = await response.json();
      await pc.setRemoteDescription(new RTCSessionDescription(answer));
    } catch (err) {
      setError(err.message || "Failed to connect to WebRTC backend");
      stopStream();
    }
  }, [drawLoop, stopStream, videoRef]);

  const sendAction = useCallback((actionPayload) => {
    const channel = channelRef.current;
    if (!channel || channel.readyState !== "open") {
      return false;
    }
    channel.send(
      JSON.stringify({
        type: "action",
        ...actionPayload,
        ts: Math.round(performance.now()),
      })
    );
    return true;
  }, []);

  const sendPing = useCallback(() => {
    const channel = channelRef.current;
    if (!channel || channel.readyState !== "open") return false;
    channel.send(JSON.stringify({ type: "ping", ts: performance.now() }));
    return true;
  }, []);

  const resetWorld = useCallback(() => {
    return sendAction({ key: "RESET", pressed: true, vector: [0, 0] });
  }, [sendAction]);

  const togglePause = useCallback(() => {
    setPaused((prev) => {
      const next = !prev;
      pausedRef.current = next;
      return next;
    });
  }, []);

  const clearError = useCallback(() => setError(""), []);

  const retry = useCallback(() => {
    setRetryCount((n) => n + 1);
    return connect();
  }, [connect]);

  return {
    status,
    iceState,
    channelReady,
    fps,
    paused,
    latencyMs,
    backendOnline,
    backendStats,
    modelStatus,
    error,
    retryCount,
    connect,
    retry,
    clearError,
    disconnect: stopStream,
    sendAction,
    sendPing,
    resetWorld,
    togglePause,
    checkBackendHealth,
    fetchBackendStats,
    fetchModelStatus,
  };
}
