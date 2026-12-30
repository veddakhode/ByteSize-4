import { useEffect, useRef, useState } from "react";
import { SplitViewport } from "./components/SplitViewport";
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
  const groundTruthRef = useRef(null);
  const videoRef = useRef(null);
  const activeKeysRef = useRef(new Set());
  const [activeKeys, setActiveKeys] = useState(() => new Set());
  const [lastAction, setLastAction] = useState("idle");
  const [actionLog, setActionLog] = useState([]);
  const [captureCount, setCaptureCount] = useState(0);
  const [resetSignal, setResetSignal] = useState(0);
  const [showAudit, setShowAudit] = useState(true);
  const [showShortcuts, setShowShortcuts] = useState(false);
  const [viewMode, setViewMode] = useState("single");
  const [modelMode, setModelMode] = useState("dummy");
  const [resolution, setResolution] = useState("320x240");

  const [resW, resH] = resolution.split("x").map(Number);

  const {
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
    disconnect,
    sendAction,
    sendPing,
    resetWorld,
    togglePause,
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
    const prev = activeKeysRef.current;
    if (pressed === prev.has(key)) return;

    const next = new Set(prev);
    if (pressed) {
      next.add(key);
    } else {
      next.delete(key);
    }
    activeKeysRef.current = next;
    setActiveKeys(next);

    const vector = computeActionVector(next);
    const sent = sendAction({ key, pressed, vector });
    const summary = `${key} ${pressed ? "down" : "up"} [${vector[0]}, ${vector[1]}]${sent ? "" : " (local)"}`;
    setLastAction(summary);
    setActionLog((logs) => [
      { id: `${Date.now()}-${Math.random()}`, text: summary },
      ...logs.slice(0, 4),
    ]);
  };

  useEffect(() => {
    const handleKeyChange = (pressed) => (event) => {
      if (pressed && event.repeat) return;
      const tag = event.target?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;

      const key = normalizeActionKey(event.key);
      if (!key) {
        if (pressed) {
          const upper = event.key.toUpperCase();
          if (upper === "V") {
            setViewMode((m) => (m === "single" ? "split" : "single"));
          } else if (upper === "R" && channelReady) {
            resetWorld();
            setResetSignal((n) => n + 1);
            setLastAction("RESET [0, 0]");
          } else if (upper === "C" && isConnected) {
            captureFrame();
          } else if (event.code === "Space" && isConnected) {
            event.preventDefault();
            togglePause();
          } else if (event.key === "?") {
            setShowShortcuts((v) => !v);
          }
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
    const onBlur = () => {
      activeKeysRef.current = new Set();
      setActiveKeys(activeKeysRef.current);
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);

    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, [sendAction, channelReady, isConnected, viewMode]);

  const captureFrame = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const link = document.createElement("a");
    link.download = `worldforge-${viewMode}-${Date.now()}.png`;
    if (viewMode === "split" && groundTruthRef.current) {
      const merged = document.createElement("canvas");
      merged.width = canvas.width * 2;
      merged.height = canvas.height;
      const ctx = merged.getContext("2d");
      ctx.drawImage(canvas, 0, 0);
      ctx.drawImage(groundTruthRef.current, canvas.width, 0);
      link.href = merged.toDataURL("image/png");
    } else {
      link.href = canvas.toDataURL("image/png");
    }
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

      {error && (
        <div className="error-banner" role="alert">
          <span>
            {error}
            {retryCount > 0 ? ` (Retry #${retryCount})` : ""}
          </span>
          <div className="btn-group">
            <button type="button" className="btn retry-btn" onClick={retry}>
              Retry Connection
            </button>
            <button
              type="button"
              className="btn secondary"
              onClick={clearError}
            >
              Dismiss
            </button>
          </div>
        </div>
      )}

      <SplitViewport
        viewMode={viewMode}
        isConnected={isConnected}
        paused={paused}
        status={status}
        fps={fps}
        latencyMs={latencyMs}
        resolution={resolution}
        modelMode={modelMode}
        resW={resW}
        resH={resH}
        activeVector={activeVector}
        resetSignal={resetSignal}
        videoRef={videoRef}
        canvasRef={canvasRef}
        groundTruthRef={groundTruthRef}
      />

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
            <span className="legend-text">
              W/A/S/D or Arrows · V: Split · R: Reset · C: Capture · Space: Pause
            </span>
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
            onClick={togglePause}
            disabled={!isConnected}
          >
            {paused ? "Resume" : "Pause"}
          </button>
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
            onClick={() => setShowShortcuts((v) => !v)}
          >
            {showShortcuts ? "Hide Keys" : "Shortcuts"}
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
              setResetSignal((n) => n + 1);
              setLastAction("RESET [0, 0]");
            }}
            disabled={!channelReady}
          >
            Reset World
          </button>
        </div>
        <span className="hint">
          {error
            ? "Connection failed — use Retry Connection above"
            : "Week 3 Day 21: Live /model/status diagnostics & Week 3 wrap-up"}
        </span>
      </footer>

      {showShortcuts && (
        <section className="audit-panel" aria-label="Keyboard Shortcuts">
          <div className="audit-header">
            <span className="audit-title">Keyboard Shortcuts</span>
            <span className="audit-score">Press ? to toggle</span>
          </div>
          <ul className="audit-list">
            {[
              ["W / A / S / D", "Move player"],
              ["Arrow Keys", "Move player (alt)"],
              ["V", "Toggle Split View"],
              ["R", "Reset World"],
              ["C", "Capture Frame PNG"],
              ["Space", "Pause / Resume"],
            ].map(([keyLabel, desc]) => (
              <li key={keyLabel} className="audit-item ok">
                <span>{keyLabel}</span>
                <span>{desc}</span>
              </li>
            ))}
          </ul>
        </section>
      )}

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
              <span>
                Model: {modelStatus.loaded ? "loaded" : "fallback"} (
                {modelStatus.device}, {modelStatus.steps} steps)
              </span>
            </div>
          </section>
        );
      })()}
    </main>
  );
}