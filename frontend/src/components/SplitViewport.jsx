import { useEffect, useRef } from "react";

export function SplitViewport({
  viewMode,
  isConnected,
  paused,
  status,
  fps,
  latencyMs,
  resolution,
  modelMode,
  resW,
  resH,
  activeVector,
  resetSignal,
  videoRef,
  canvasRef,
  groundTruthRef,
}) {
  const posRef = useRef({ x: 0.5, y: 0.5 });
  const vecRef = useRef(activeVector);
  vecRef.current = activeVector;

  useEffect(() => {
    posRef.current = { x: 0.5, y: 0.5 };
  }, [resetSignal]);

  useEffect(() => {
    if (viewMode !== "split") return;
    let rafId = null;

    const renderReference = () => {
      const canvas = groundTruthRef.current;
      if (canvas) {
        const ctx = canvas.getContext("2d");
        const [vx, vy] = vecRef.current;
        const speed = 0.008;
        posRef.current.x = Math.min(0.92, Math.max(0.08, posRef.current.x + vx * speed));
        posRef.current.y = Math.min(0.92, Math.max(0.08, posRef.current.y - vy * speed));

        ctx.fillStyle = "#060b14";
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        ctx.strokeStyle = "#1e293b";
        ctx.lineWidth = 1;
        for (let gx = 0; gx < canvas.width; gx += 32) {
          ctx.beginPath();
          ctx.moveTo(gx, 0);
          ctx.lineTo(gx, canvas.height);
          ctx.stroke();
        }
        for (let gy = 0; gy < canvas.height; gy += 32) {
          ctx.beginPath();
          ctx.moveTo(0, gy);
          ctx.lineTo(canvas.width, gy);
          ctx.stroke();
        }

        const boxSize = Math.max(18, Math.round(canvas.width * 0.08));
        const px = Math.round(posRef.current.x * canvas.width - boxSize / 2);
        const py = Math.round(posRef.current.y * canvas.height - boxSize / 2);
        ctx.fillStyle = "#10b981";
        ctx.fillRect(px, py, boxSize, boxSize);
      }
      rafId = requestAnimationFrame(renderReference);
    };

    rafId = requestAnimationFrame(renderReference);
    return () => {
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, [groundTruthRef, viewMode]);

  return (
    <section className={`viewport-grid ${viewMode}`}>
      <div className={`viewport ${isConnected ? "live" : ""}`}>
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
            <span>{paused ? "PAUSED" : `${fps} FPS`}</span>
            <span>{latencyMs !== null ? `${latencyMs}ms` : "-- ms"}</span>
            <span>{resolution}</span>
            <span>{modelMode === "dit" ? "DiT · 4 steps" : "Dummy · 0 steps"}</span>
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
          <span className="pane-label ref">Ground Truth (Reference)</span>
          <canvas
            ref={groundTruthRef}
            width={resW}
            height={resH}
            className="world-canvas"
          />
          <div className="hud-overlay">
            <span>REF · 60 FPS</span>
            <span>Ground Truth</span>
            <span>
              [{activeVector[0]}, {activeVector[1]}]
            </span>
          </div>
        </div>
      )}
    </section>
  );
}
