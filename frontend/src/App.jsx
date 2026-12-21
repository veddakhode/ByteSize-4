import { useEffect, useRef, useState } from "react";
import { useWebRTC } from "./hooks/useWebRTC";
import "./App.css";

const ACTION_KEYS = new Set(["W", "A", "S", "D"]);
const KEY_ALIASES = {
  ARROWUP: "W",
  ARROWDOWN: "S",
  ARROWLEFT: "A",
  ARROWRIGHT: "D",
};

function normalizeActionKey(rawKey) {
  const upper = rawKey.toUpperCase();
  if (ACTION_KEYS.has(upper)) return upper;
  return KEY_ALIASES[upper] || null;
}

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
  const [actionLog, setActionLog] = useState([]);
  const [captureCount, setCaptureCount] = useState(0);
  const [showAudit, setShowAudit] = useState(true);
  const [viewMode, setViewMode] = useState("single");
  const [modelMode, setModelMode] = useState("dummy");
  const [resolution, setResolution] = useState("320x240");

  const [resW, resH] = resolution.split("x").map(Number);

  const {
    status,
    iceState,
    channelReady,
    fps,
    latencyMs,
    backendOnline,
    backendStats,
    error,
    connect,
    disconnect,
    sendAction,
    sendPing,
    resetWorld,
    checkBackendHealth,
    fetchBackendStats,
  } = useWebRTC({ canvasRef, videoRef });

  const isConnected = status === "connected";
  const activeVector = computeActionVector(activeKeys);
  const isHolding = activeKeys.size > 0;

  useEffect(() => {
    if (!channelReady) return;
    sendPing();
    fetchBackendStats();
    const timer = setInterval(() => {
      sendPing();
      fetchBackendStats();
    }, 2000);
    return () => clearInterval(timer);
  }, [channelReady, fetchBackendStats, sendPing]);

  const triggerKey = (key, pressed) => {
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
      const summary = `${key} ${pressed ? "down" : "up"} [${vector[0]}, ${vector[1]}]${sent ? "" : " (local)"}`;
      setLastAction(summary);
      setActionLog((logs) => [
        { id: `${Date.now()}-${Math.random()}`, text: summary },
        ...logs.slice(0, 4),
      ]);
      return next;
    });
  };

  useEffect(() => {
    const handleKeyChange = (pressed) => (event) => {
      if (pressed && event.repeat) return;
      const tag = event.target?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;

      const key = normalizeActionKey(event.key);
      if (!key) {
        if (pressed && event.key.toUpperCase() === "V") {
          setViewMode((m) => (m === "single" ? "split" : "single"));
        }
        return;
      }
      if (event.key.startsWith("Arrow")) {
        event.preventDefault();
      }
      triggerKey(key, pressed);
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

  const captureFrame = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const link = document.createElement("a");
    link.download = `worldforge-frame-${Date.now()}.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
    setCaptureCount((count) => count + 1);
  };

  return (
    <main className="app">
      <header className="header">
        <h1>WorldForge Playground</h1>
        <div className="telemetry">
          <span
            className={`metric-pill ${
              backendOnline === true ? "good" : backendOnline === false ? "warn" : ""
            }`}
            onClick={checkBackendHealth}
            title="Click to re-check backend /health"
            style={{ cursor: "pointer" }}
          >
            API:{" "}
            {backendOnline === null
              ? "..."
              : backendOnline
              ? "online"
              : "offline"}
          </span>
          <select
            className="metric-select"
            aria-label="Model mode"
            value={modelMode}
            onChange={(e) => setModelMode(e.target.value)}
            disabled={isConnected}
          >
            <option value="dummy">Mode: Dummy Track</option>
            <option value="dit">Mode: Neural DiT</option>
          </select>
          <select
            className="metric-select"
            aria-label="Stream resolution"
            value={resolution}
            onChange={(e) => setResolution(e.target.value)}
            disabled={isConnected}
          >
            <option value="320x240">320×240</option>
            <option value="640x480">640×480</option>
          </select>
          <span className="metric-pill">
            Peers: {backendStats.activePeers}
          </span>
          <span className="metric-pill">FPS: {isConnected ? fps : "--"}</span>
          <span
            className={`metric-pill ${
              latencyMs !== null && latencyMs <= 15 ? "good" : ""
            }`}
          >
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

      <section className={`viewport-grid ${viewMode}`}>
        <div className="viewport">
          {viewMode === "split" && (
            <span className="pane-label">Imagined World (WebRTC)</span>
          )}
          <video ref={videoRef} muted playsInline hidden />
          <canvas
            ref={canvasRef}
            width={resW}
            height={resH}
            className="world-canvas"
          />
          {isConnected ? (
            <div className="hud-overlay">
              <span>{fps} FPS</span>
              <span>{latencyMs !== null ? `${latencyMs}ms` : "-- ms"}</span>
              <span>{resolution}</span>
              <span>{modelMode === "dit" ? "DiT" : "Dummy"}</span>
            </div>
          ) : (
            <div className="canvas-placeholder">
              <p>
                {status === "connecting"
                  ? "Negotiating WebRTC session..."
                  : "Click Connect Stream to launch WorldForge"}
              </p>
            </div>
          )}
        </div>

        {viewMode === "split" && (
          <div className="viewport">
            <span className="pane-label">Ground Truth (Reference)</span>
            <div className="canvas-placeholder">
              <p>Ground Truth stream hooks in Week 3/4</p>
            </div>
          </div>
        )}
      </section>

      <section className="keypad-bar">
        <div className="keypad-left">
          <div className="wasd-grid" aria-label="WASD action controls">
            <div className="wasd-row">
              <button
                type="button"
                className={`keycap ${activeKeys.has("W") ? "active" : ""}`}
                onPointerDown={() => triggerKey("W", true)}
                onPointerUp={() => triggerKey("W", false)}
                onPointerLeave={() => triggerKey("W", false)}
              >
                W
              </button>
            </div>
            <div className="wasd-row">
              {["A", "S", "D"].map((k) => (
                <button
                  key={k}
                  type="button"
                  className={`keycap ${activeKeys.has(k) ? "active" : ""}`}
                  onPointerDown={() => triggerKey(k, true)}
                  onPointerUp={() => triggerKey(k, false)}
                  onPointerLeave={() => triggerKey(k, false)}
                >
                  {k}
                </button>
              ))}
            </div>
          </div>
          <div className="control-legend">
            <span className={`hold-pill ${isHolding ? "holding" : ""}`}>
              {isHolding
                ? `HOLDING [${activeVector[0]}, ${activeVector[1]}]`
                : "IDLE [0, 0]"}
            </span>
            <span className="legend-text">W/A/S/D or Arrows · V: Split View</span>
          </div>
        </div>
        <div className="action-readout">
          <div className="action-header">
            <span className="action-label">Last Action</span>
            {actionLog.length > 0 && (
              <button
                type="button"
                className="clear-log-btn"
                onClick={() => {
                  setActionLog([]);
                  setLastAction("idle");
                }}
              >
                Clear
              </button>
            )}
          </div>
          <code className="action-value">{lastAction}</code>
          {actionLog.length > 0 && (
            <ul className="action-log" aria-label="Recent actions">
              {actionLog.map((entry) => (
                <li key={entry.id}>{entry.text}</li>
              ))}
            </ul>
          )}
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
            onClick={captureFrame}
            disabled={!isConnected}
            title="Download current canvas frame as PNG for Mid-Review audit"
          >
            Capture Frame{captureCount > 0 ? ` (${captureCount})` : ""}
          </button>
          <button
            className="btn secondary"
            onClick={() =>
              setViewMode((m) => (m === "single" ? "split" : "single"))
            }
          >
            {viewMode === "single" ? "Split View" : "Single View"}
          </button>
          <button
            className="btn secondary"
            onClick={() => setShowAudit((v) => !v)}
          >
            {showAudit ? "Hide Audit" : "Show Audit"}
          </button>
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
            : "Week 2 Day 13: Model mode & stream resolution selectors"}
        </span>
      </footer>

      {showAudit && (() => {
        const checks = [
          { label: "Backend API (/health)", ok: backendOnline === true },
          { label: "WebRTC Stream", ok: isConnected },
          { label: "DataChannel Open", ok: channelReady },
          {
            label: "RTT <15ms Target",
            ok: latencyMs !== null && latencyMs <= 15,
          },
          { label: "Frame Captured (PNG)", ok: captureCount > 0 },
        ];
        const passed = checks.filter((c) => c.ok).length;
        return (
          <section className="audit-panel" aria-label="Mid-Review Quick Audit">
            <div className="audit-header">
              <span className="audit-title">Mid-Review Quick Audit</span>
              <span
                className={`audit-score ${
                  passed === checks.length ? "ready" : ""
                }`}
              >
                {passed}/{checks.length} ready
              </span>
            </div>
            <ul className="audit-list">
              {checks.map((item) => (
                <li
                  key={item.label}
                  className={`audit-item ${item.ok ? "ok" : "pending"}`}
                >
                  <span>{item.ok ? "PASS" : "WAIT"}</span>
                  <span>{item.label}</span>
                </li>
              ))}
            </ul>
            <div className="audit-diag">
              <span>Peers: {backendStats.activePeers}</span>
              <span>Open DCs: {backendStats.openDatachannels}</span>
              <span>ICE: {iceState}</span>
              <span>Captures: {captureCount}</span>
            </div>
          </section>
        );
      })()}
    </main>
  );
}
