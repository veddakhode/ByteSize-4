import { useEffect, useRef, useState } from "react";
import "./App.css";

const BACKEND_URL = "http://localhost:8000";

export default function App() {
  const canvasRef = useRef(null);
  const videoRef = useRef(null);
  const pcRef = useRef(null);
  const rafRef = useRef(null);

  const [status, setStatus] = useState("disconnected");
  const [error, setError] = useState("");

  const stopStream = () => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (pcRef.current) {
      pcRef.current.close();
      pcRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setStatus("disconnected");
  };

  useEffect(() => stopStream, []);

  const drawLoop = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (video && canvas && video.readyState >= 2) {
      const ctx = canvas.getContext("2d");
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    }
    rafRef.current = requestAnimationFrame(drawLoop);
  };

  const connectWebRTC = async () => {
    setError("");
    setStatus("connecting");

    try {
      const pc = new RTCPeerConnection();
      pcRef.current = pc;

      // Placeholder DataChannel for Week 2 W/A/S/D action streaming
      pc.createDataChannel("actions", { ordered: false, maxRetransmits: 0 });
      pc.addTransceiver("video", { direction: "recvonly" });

      pc.ontrack = (event) => {
        const video = videoRef.current;
        if (video && event.streams[0]) {
          video.srcObject = event.streams[0];
          video.play().catch(() => {});
          if (!rafRef.current) {
            rafRef.current = requestAnimationFrame(drawLoop);
          }
        }
      };

      pc.onconnectionstatechange = () => {
        setStatus(pc.connectionState);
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
  };

  const isConnected = status === "connected";

  return (
    <main className="app">
      <header className="header">
        <h1>WorldForge Playground</h1>
        <span className={`status-badge ${isConnected ? "connected" : ""}`}>
          {status}
        </span>
      </header>

      <section className="viewport">
        <video ref={videoRef} muted playsInline hidden />
        <canvas
          ref={canvasRef}
          width={320}
          height={240}
          className="world-canvas"
        />
      </section>

      <footer className="controls">
        {isConnected || status === "connecting" ? (
          <button className="btn disconnect" onClick={stopStream}>
            Disconnect
          </button>
        ) : (
          <button className="btn" onClick={connectWebRTC}>
            Connect Stream
          </button>
        )}
        <span className="hint">
          {error ? error : "Week 1: Dummy 30 FPS aiortc WebRTC stream"}
        </span>
      </footer>
    </main>
  );
}
