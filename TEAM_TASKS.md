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

### Dec 16 (Day 8 — Today)
- **Ved (`feat/frontend-ui`):** Update `TEAM_TASKS.md` + add live keyboard shortcut legend / action-hold indicator in `frontend/` for smooth `W/A/S/D` control testing.
- **Simhadri (`feat/simhadri-backend`):** Add `/stats` endpoint (active peer count, ICE/DataChannel status) in `backend/main.py` so frontend/monitoring can inspect backend health.
- **Indhu (`feature/backend`):** Add a `GET /actions/schema` or `WorldTrack` state snapshot helper in `backend/video_track.py` (position, last action, frame count) for Mid-Review debugging.
- **Aswini (`feature/aswini`):** Run a **smoke training loop** (few epochs on Colab T4) for `ActionConditionedDiT` in `ml_pipeline/` and log training loss + sample predicted latent shape.

### Dec 17 – Dec 19 (Days 9–11 — Mid-Review Controllability & Coherence)
- **Frontend & Backend:** End-to-end test of `<15ms` DataChannel latency with `W/A/S/D` + `RESET` + `/stats`, and prepare side-by-side frame capture hooks.
- **ML Pipeline:** Train `ActionConditionedDiT` on Atari/maze latents on Colab T4; verify **Controllability Audit** (`A` vs `D` deterministic shift) and **30-frame autoregressive coherence**.

### Dec 20 – Dec 22 (Mid-Review Window)
- Verify every member has **10+ distinct green commit days** on their own branch in Infotact.
- Save **Week 2 Write-up** on Infotact and present the Mid-Review demo.
