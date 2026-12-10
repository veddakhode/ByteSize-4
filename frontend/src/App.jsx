import { useRef } from "react";
import { useWebRTC } from "./hooks/useWebRTC";
import "./App.css";

export default function App() {
  const canvasRef = useRef(null);
  const videoRef = useRef(null);
  const { status, iceState, fps, error, connect, disconnect } = useWebRTC({
    canvasRef,
    videoRef,
  });

  const isConnected = status === "connected";

  return (
    <main className="app">
      <header className="header">
        <h1>WorldForge Playground</h1>
        <div className="telemetry">
          <span className="metric-pill">FPS: {isConnected ? fps : "--"}</span>
          <span className="metric-pill">ICE: {iceState}</span>
          <span className={`status-badge ${isConnected ? "connected" : ""}`}>
            {status}
          </span>
        </div>
      </header>

      <section className="viewport">
        <video ref={videoRef} muted playsInline hidden />
        <canvas
          ref={canvasRef}
          width={320}
          height={240}
          className="world-canvas"
        />
        {isConnected && (
          <div className="hud-overlay">
            <span>{fps} FPS</span>
            <span>320×240</span>
          </div>
        )}
      </section>

      <footer className="controls">
        {isConnected || status === "connecting" ? (
          <button className="btn disconnect" onClick={disconnect}>
            Disconnect
          </button>
        ) : (
          <button className="btn" onClick={connect}>
            Connect Stream
          </button>
        )}
        <span className="hint">
          {error ? error : "Week 1 Day 2: WebRTC hook + live FPS & ICE telemetry"}
        </span>
      </footer>
    </main>
  );
}
