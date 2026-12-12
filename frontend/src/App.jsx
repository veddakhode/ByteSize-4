import { useEffect, useRef, useState } from "react";
import { useWebRTC } from "./hooks/useWebRTC";
import "./App.css";

const ACTION_KEYS = new Set(["W", "A", "S", "D"]);

function computeActionVector(keys) {
  const x = (keys.has("D") ? 1 : 0) - (keys.has("A") ? 1 : 0);
  const y = (keys.has("W") ? 1 : 0) - (keys.has("S") ? 1 : 0);
  return [x, y];
}

export default function App() {
  const canvasRef = useRef(null);
  const videoRef = useRef(null);
  const [activeKeys, setActiveKeys] = useState(() => new Set());
  const [lastAction, setLastAction] = useState("idle");

  const {
    status,
    iceState,
    channelReady,
    fps,
    latencyMs,
    error,
    connect,
    disconnect,
    sendAction,
    sendPing,
    resetWorld,
  } = useWebRTC({ canvasRef, videoRef });

  const isConnected = status === "connected";

  useEffect(() => {
    if (!channelReady) return;
    sendPing();
    const timer = setInterval(sendPing, 2000);
    return () => clearInterval(timer);
  }, [channelReady, sendPing]);

  useEffect(() => {
    const handleKeyChange = (pressed) => (event) => {
      if (pressed && event.repeat) return;
      const key = event.key.toUpperCase();
      if (!ACTION_KEYS.has(key)) return;

      setActiveKeys((prev) => {
        if (pressed && prev.has(key)) return prev;
        if (!pressed && !prev.has(key)) return prev;

        const next = new Set(prev);
        if (pressed) {
          next.add(key);
        } else {
          next.delete(key);
        }

        const vector = computeActionVector(next);
        const sent = sendAction({ key, pressed, vector });
        setLastAction(
          `${key} ${pressed ? "down" : "up"} [${vector[0]}, ${vector[1]}]${sent ? "" : " (local)"}`
        );
        return next;
      });
    };

    const onKeyDown = handleKeyChange(true);
    const onKeyUp = handleKeyChange(false);
    const onBlur = () => setActiveKeys(new Set());

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);

    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, [sendAction]);

  return (
    <main className="app">
      <header className="header">
        <h1>WorldForge Playground</h1>
        <div className="telemetry">
          <span className="metric-pill">FPS: {isConnected ? fps : "--"}</span>
          <span className="metric-pill">
            RTT: {latencyMs !== null ? `${latencyMs}ms` : "--"}
          </span>
          <span className="metric-pill">ICE: {iceState}</span>
          <span className="metric-pill">
            DC: {channelReady ? "open" : "closed"}
          </span>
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
            <span>{latencyMs !== null ? `${latencyMs}ms` : "-- ms"}</span>
            <span>320×240</span>
          </div>
        )}
      </section>

      <section className="keypad-bar">
        <div className="wasd-grid" aria-label="WASD action controls">
          <div className="wasd-row">
            <span className={`keycap ${activeKeys.has("W") ? "active" : ""}`}>
              W
            </span>
          </div>
          <div className="wasd-row">
            {["A", "S", "D"].map((k) => (
              <span
                key={k}
                className={`keycap ${activeKeys.has(k) ? "active" : ""}`}
              >
                {k}
              </span>
            ))}
          </div>
        </div>
        <div className="action-readout">
          <span className="action-label">Last Action</span>
          <code className="action-value">{lastAction}</code>
        </div>
      </section>

      <footer className="controls">
        <div className="btn-group">
          {isConnected || status === "connecting" ? (
            <button className="btn disconnect" onClick={disconnect}>
              Disconnect
            </button>
          ) : (
            <button className="btn" onClick={connect}>
              Connect Stream
            </button>
          )}
          <button
            className="btn secondary"
            onClick={() => {
              resetWorld();
              setLastAction("RESET [0, 0]");
            }}
            disabled={!channelReady}
          >
            Reset World
          </button>
        </div>
        <span className="hint">
          {error
            ? error
            : "Week 1 Day 4: DataChannel RTT latency HUD + Reset World action"}
        </span>
      </footer>
    </main>
  );
}
