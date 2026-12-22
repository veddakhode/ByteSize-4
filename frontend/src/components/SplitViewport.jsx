export function SplitViewport({
  viewMode,
  isConnected,
  status,
  fps,
  latencyMs,
  resolution,
  modelMode,
  resW,
  resH,
  videoRef,
  canvasRef,
  groundTruthRef,
}) {
  return (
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
          <canvas
            ref={groundTruthRef}
            width={resW}
            height={resH}
            className="world-canvas"
          />
          <div className="canvas-placeholder">
            <p>Ground Truth stream hooks in Week 3/4</p>
          </div>
        </div>
      )}
    </section>
  );
}
