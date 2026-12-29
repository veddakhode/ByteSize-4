# WorldForge — Complete Team Guide & Day-by-Day Task Board

Use this file as your single source of truth from **Mid-Review through Final Review**. You do not need to wait for daily messages—follow your branch's day-wise tasks below, test locally, and push every day.

---

## 1. Mandatory Git & Infotact Rules (Read Before Every Commit)
1. **Work ONLY on your assigned branch** (never push directly to `main`):
   - **Ved (`veddakhode`):** `feat/frontend-ui` → owns `frontend/`
   - **Simhadri:** `feat/simhadri-backend` → owns `backend/`
   - **Indhu (`indhureddy-24`):** `feature/backend` → owns `backend/`
   - **Aswini (`aswiniram05`):** `feature/aswini` → owns `ml_pipeline/`
2. **Start every day by syncing with `main`:**
   ```bash
   git pull origin main
   ```
3. **Commit every single day (50+ changed characters):**
   - **Mid Review (Weeks 1–2):** Minimum **10 distinct green commit days** on your assigned branch.
   - **Final Review (Weeks 3–4):** **20 consecutive days** with at least 1 valid commit (50+ changed chars) every day — **no gaps allowed**.
   - Multiple commits on the same day count as **1 day**. Empty/tiny commits (<50 chars) do **not** count.
4. **Check the `WorldForge Auto-Audit` after every push:**
   - Open the **Actions** tab (or the bottom of your Pull Request's **Conversation** tab) to confirm:
     - `Branch Check` = ✅
     - `Module Alignment` = ✅
     - `Infotact 50+ Chars` = ✅ (`>= 50`)
     - `Backend Syntax` / `Frontend Build` / `ML & Hygiene` = `success`
5. **Open a Pull Request** to `main` once your daily/feature work passes CI.

---

## 2. How to Run & Test Locally Before Pushing
- **Backend (run from repo root):**
  ```powershell
  backend\venv\Scripts\python.exe -m unittest backend\test_world_track.py
  backend\venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000 --reload
  ```
- **Frontend:**
  ```powershell
  npm run build --prefix frontend
  npm run dev --prefix frontend
  ```
- **ML Notebooks (`ml_pipeline/`):**
  - Keep all `.ipynb` files inside `ml_pipeline/` (no duplicate `(1).ipynb` or `.ipynb.ipynb` files).
  - Never commit `*.pt`, `*.pth`, `*.mp4`, or `data/` (already in `.gitignore`).

---

## 3. Day-by-Day Roadmap

### Week 2 Wrap-Up & Mid-Review (`Dec 18 – Dec 22`)

#### Dec 18 (Day 10)
- **Ved (`feat/frontend-ui`):** Wire `/stats` peer telemetry into React HUD + update `TEAM_TASKS.md`. *(Done)*
- **Simhadri (`feat/simhadri-backend`):** Open PR for Dec 17 ping/pong tests (`9260e29`); add `/stats` + `peer_recovery` unit tests in `backend/`.
- **Indhu (`feature/backend`):** Add a **30-frame rollout consistency test** in `backend/test_world_track.py` verifying `PlayerWorldTrack` state & frame count across 30 consecutive frames.
- **Aswini (`feature/aswini`):** Run **30-frame autoregressive coherence** check & save Mid-Review loss/rollout plots in `ml_pipeline/WorldForge_ML_Pipeline_ipynb.ipynb`.

#### Dec 19 (Day 11 — Mid-Review Rehearsal)
- **Ved (`feat/frontend-ui`):** Add Mid-Review status checklist / quick-audit banner or connection diagnostics polish in `frontend/`.
- **Simhadri (`feat/simhadri-backend`):** Add WebRTC `/offer` + `/health` FastAPI `TestClient` integration tests in `backend/`.
- **Indhu (`feature/backend`):** Add `GET /world/snapshot` (or expose `WorldTrack.get_snapshot()` via `/stats`) for Mid-Review debugging.
- **Aswini (`feature/aswini`):** Document Mid-Review audit results (`A` vs `D` shift metrics + 30-frame PSNR/MSE) in markdown cells in `ml_pipeline/WorldForge_ML_Pipeline_ipynb.ipynb`.

#### Dec 20 (Day 12)
- **Ved (`feat/frontend-ui`):** Prepare **Split-View Layout toggle** (`Single View` vs `Split View` stub) in `frontend/` for Week 3/4 Ground Truth vs. Imagined World comparison.
- **Simhadri (`feat/simhadri-backend`):** Add configurable frame rate / resolution environment settings (`WORLDFORGE_FPS`, `WORLDFORGE_WIDTH`, `WORLDFORGE_HEIGHT`) in `backend/`.
- **Indhu (`feature/backend`):** Refactor `WorldTrack` interface in `backend/video_track.py` so a PyTorch/ONNX neural model track can subclass it cleanly.
- **Aswini (`feature/aswini`):** Add **history noise augmentation** utilities to DiT training in `ml_pipeline/` to prevent autoregressive drift/blurring.

#### Dec 21 (Day 13)
- **Ved (`feat/frontend-ui`):** Add model mode badge (`Dummy Track` vs `Neural DiT`) & stream resolution selector in `frontend/`.
- **Simhadri (`feat/simhadri-backend`):** Add structured latency metrics (`action_to_frame_ms`) in `backend/main.py` logs & `/stats`.
- **Indhu (`feature/backend`):** Add `NeuralWorldTrack` stub in `backend/video_track.py` with fallback to `PlayerWorldTrack` when weights are absent.
- **Aswini (`feature/aswini`):** Implement **DDIM step-reduction** (50 steps → 4 steps) evaluation cell in `ml_pipeline/`.

#### Dec 22 (Day 14 — Week 2 Infotact Cutoff)
- **All Members:** Submit **Week 2 Write-up** (`16 Dec – 22 Dec`) on Infotact + push at least 1 meaningful commit today:
  - **Ved:** Polish Split-View canvas layout CSS & responsive controls.
  - **Simhadri:** Add graceful DataChannel backpressure / rate-limiting check in `backend/main.py`.
  - **Indhu:** Add unit tests for `NeuralWorldTrack` fallback behavior in `backend/test_world_track.py`.
  - **Aswini:** Benchmark 4-step DDIM inference FPS on Colab T4 and log timings in `ml_pipeline/`.

---

### Week 3 — Distillation, Stabilization & Neural Backend (`Dec 23 – Dec 29`)

#### Dec 23 (Day 15)
- **Ved:** Add dual-canvas `"Ground Truth vs. Imagined World"` split-screen component in `frontend/src/`.
- **Simhadri:** Support dual-frame or metadata mode switching (`?mode=neural` / DataChannel mode message) in `backend/main.py`.
- **Indhu:** Add lightweight checkpoint loader helper (`load_world_model`) in `backend/` with clear missing-weights handling.
- **Aswini:** Implement **Consistency Distillation** (2–4 steps) training loop in `ml_pipeline/` on Colab T4.

#### Dec 24 (Day 16)
- **Ved:** Wire split-view toggle + side-by-side frame capture in `frontend/src/App.jsx`.
- **Simhadri:** Add `/model/status` endpoint reporting loaded model type, device (CPU/CUDA), and inference step count.
- **Indhu:** Implement latent-buffer rolling window (past $N$ frames + action embedding input) in `NeuralWorldTrack`.
- **Aswini:** Export distilled DiT + VAE lightweight inference weights & write `ml_pipeline/inference.py` (Colab/local CPU compatible).

#### Dec 25 (Day 17)
- **Ved:** Add FPS + inference-step HUD badges per pane in Split View.
- **Simhadri:** Add error recovery / automatic fallback to `PlayerWorldTrack` if `NeuralWorldTrack` raises an inference error.
- **Indhu:** Add inference-loop timing instrumentation (`inference_ms`) in `backend/video_track.py`.
- **Aswini:** Validate distilled 2–4 step model on 30-frame rollout with history noise augmentation and compare drift vs. 50-step baseline.

#### Dec 26 (Day 18)
- **Ved:** Add keyboard shortcut overlay (`R` = Reset, `C` = Capture, `Space` = Pause/Resume) in `frontend/`.
- **Simhadri:** Add WebSocket/HTTP fallback health & stats diagnostics tests in `backend/`.
- **Indhu:** Optimize frame resizing & RGB24 conversion in `NeuralWorldTrack` to keep 30 FPS smooth.
- **Aswini:** Add `ml_pipeline/README.md` documenting dataset, VAE, DiT architecture, and Colab T4 instructions.

#### Dec 27 (Day 19)
- **Ved:** Add connection retry / auto-reconnect button state and error banner polish in `useWebRTC.js`.
- **Simhadri:** Add CORS env config (`WORLDFORGE_ORIGINS`) and clean startup banner in `backend/main.py`.
- **Indhu:** Add action-to-tensor mapping unit tests for `W/A/S/D` + `RESET` in `backend/test_world_track.py`.
- **Aswini:** Create quantized/FP16 export script in `ml_pipeline/` for fast T4/CPU inference.

#### Dec 28 – Dec 29 (Days 20–21 — Week 3 Integration)
- **Frontend & Backend:** Hook distilled model pipeline into `aiortc` (`NeuralWorldTrack`), test live browser playability, and verify `<15ms` DataChannel RTT.
- **ML Pipeline:** Finalize Week 3 distillation benchmarks and submit **Week 3 Write-up** on Infotact.

---

### Dec 29 (Day 21 — End of Week 3 & Integration Check)
- **Ved (`feat/frontend-ui`):** Wired live `GET /model/status` polling into `useWebRTC.js` + diagnostics bar (`PR #36`). Save **Week 3 Write-up** on Infotact.
- **Simhadri (`feat/simhadri-backend`):** Run `git pull origin main`; add an integration check verifying `/model/status`, `/stats`, and `<15ms` DataChannel ping/pong RTT together, or start scaffolding `backend/env.py`.
- **Indhu (`feature/backend`):** Run `git pull origin main`; finalize `NeuralWorldTrack` error-handling & RGB24 resizing checks in `backend/video_track.py`.
- **Aswini (`feature/aswini`):** Run `git pull origin main`; finalize Week 3 distillation benchmark notes and save **Week 3 Write-up** on Infotact.

---

### Week 4 — Split-View Polish, Gym API & Final Review (`Dec 30 – Jan 4`)

#### Dec 30 (Day 22 — Week 4 Kickoff)
- **Ved (`feat/frontend-ui`):** Polish **"Ground Truth vs. Imagined World"** side-by-side Split View styling, alignment, and live FPS/RTT/steps HUD.
- **Simhadri (`feat/simhadri-backend`):** Build `backend/env.py` with `WorldForgeEnv` (`reset()`, `step(action)` returning `(obs, reward, terminated, truncated, info)`).
- **Indhu (`feature/backend`):** Connect `WorldForgeEnv` to `PlayerWorldTrack` / `NeuralWorldTrack` frame rendering so headless RL calls return RGB observations.
- **Aswini (`feature/aswini`):** Write a lightweight RL rollout script in `ml_pipeline/` that drives `WorldForgeEnv` across `W/A/S/D` actions.

#### Dec 31 (Day 23 — Gym API & HUD Completion)
- **Ved (`feat/frontend-ui`):** Add a Final Review demo mode polish (clean idle state, responsive layout check, updated shortcut/controls legend).
- **Simhadri (`feat/simhadri-backend`):** Add `pytest` unit tests in `backend/test_env.py` covering `reset()` and `step(action)` for all `W/A/S/D` + `RESET` actions.
- **Indhu (`feature/backend`):** Validate `WorldForgeEnv` observation shapes, dtype (`uint8`), and deterministic resets across 30+ steps.
- **Aswini (`feature/aswini`):** Save sample demo rollout metrics & plots from `WorldForgeEnv` in `ml_pipeline/WorldForge_ML_Pipeline_ipynb.ipynb`.

#### Jan 1 (Day 24 — Full System Verification)
- **Ved (`feat/frontend-ui`):** Run `npm run build --prefix frontend`, test live Split View + `R`/`C`/`V`/`Space`, and capture Final Review demo screenshots.
- **Simhadri & Indhu (`backend/`):** Run `pytest backend`, fix any edge-case warnings, and verify `/health`, `/stats`, `/model/status`, and `/offer`.
- **Aswini (`feature/aswini`):** Add concise `ml_pipeline/README.md` summarizing dataset, 3D/2D VAE, DiT distillation, and Colab T4 run steps.

#### Jan 2 (Day 25 — Documentation & Demo Rehearsal)
- **All Members:** Run a full end-to-end demo rehearsal (`uvicorn backend.main:app --port 8000` + `npm run dev --prefix frontend`) and update root `README.md` with final architecture, setup commands, and results.

#### Jan 3 – Jan 4 (Days 26–27 — Final Review & Wrap-Up)
- **All Members:**
  - Verify **20 consecutive green commit days** (Weeks 3–4) on Infotact (UTC dates!).
  - Submit **Week 4 Write-up** + Final Review checklist.
  - Present the live browser-playable **WorldForge** neural world simulator demo.
