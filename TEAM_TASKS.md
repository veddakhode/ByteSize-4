# WorldForge — Team Daily Task Board

Check your branch's section below every day before starting work.
**Infotact Rules Reminder:**
- Push at least **1 meaningful commit (50+ changed characters)** every day on **your own assigned branch**.
- Never push directly to `main` — open a Pull Request when your feature is ready.
- Wait for green **WorldForge CI & Infotact Checks** before requesting a merge.

---

## Team Branches
- **Ved (`veddakhode`):** `feat/frontend-ui` — `frontend/`
- **Simhadri:** `feat/simhadri-backend` — `backend/`
- **Indhu (`indhureddy-24`):** `feature/backend` — `backend/`
- **Aswini (`aswiniram05`):** `feature/aswini` — `ml_pipeline/`

---

## Week 2 — Action Control, DiT Training & Mid-Review Prep (Dec 16 – Dec 22)

### Dec 17 (Day 9 — Today)
- **Ved (`feat/frontend-ui`):** Add **Capture Frame (PNG)** button in `frontend/` for Mid-Review controllability screenshots + update `TEAM_TASKS.md`.
- **Simhadri (`feat/simhadri-backend`):** Run `git pull origin main`, then add a **Mid-Review Controllability Audit** helper or `/stats` test script in `backend/` verifying `A` vs `D` action routing and `<15ms` ping/pong RTT.
- **Indhu (`feature/backend`):** Run `git pull origin main`, then add a **30-frame rollout state check** in `backend/video_track.py` tests confirming `PlayerWorldTrack` maintains consistent state across 30+ consecutive frames. *(Already pushed `76309cb` today!)*
- **Aswini (`feature/aswini`):** Run `git pull origin main`, then run **Mid-Review Controllability & 30-Frame Coherence evaluation** on `ActionConditionedDiT` in `ml_pipeline/` (`A` vs `D` shift comparison + 30-frame rollout).

### Dec 18 – Dec 19 (Days 10–11 — Pre-Mid-Review Freeze)
- **Frontend & Backend:** End-to-end live test (`http://localhost:5173` + `uvicorn`), capture `A` vs `D` screenshots, and verify `<15ms` DataChannel latency.
- **ML Pipeline:** Save best DiT checkpoint metrics/plots in notebook outputs and finalize Mid-Review evaluation cells.

### Dec 20 – Dec 22 (Mid-Review Window)
- Verify every member has **10+ distinct green commit days** on their own branch in Infotact.
- Save **Week 2 Write-up** on Infotact and present the Mid-Review demo.
