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

## Week 2 — Pre-Mid-Review Freeze & Mid-Review Demo (Dec 18 – Dec 22)

### Dec 18 (Day 10 — Today)
- **Ved (`feat/frontend-ui`):** Wire live `/stats` peer telemetry into React HUD, run end-to-end local stream check, and update `TEAM_TASKS.md`.
- **Simhadri (`feat/simhadri-backend`):** Open a PR for your Dec 17 ping/pong tests (`9260e29`), then add a `/stats` + `peer_recovery` verification test in `backend/` for today's Dec 18 commit.
- **Indhu (`feature/backend`):** Run `git pull origin main`, then add a quick **30-frame rollout consistency test** in `backend/test_world_track.py` (verifying `PlayerWorldTrack` position + frame count across 30 consecutive frames).
- **Aswini (`feature/aswini`):** Run `git pull origin main`, then run **30-frame autoregressive coherence** check & save Mid-Review loss/rollout plots in `ml_pipeline/WorldForge_ML_Pipeline_ipynb.ipynb`.

### Dec 19 (Day 11 — Final Mid-Review Rehearsal)
- **All Members:** Run end-to-end test (`uvicorn backend.main:app` + `npm run dev --prefix frontend`), capture `A` vs `D` screenshots, and verify everyone has **10+ distinct green commit days** on their Infotact branch.

### Dec 20 – Dec 22 (Mid-Review Window & Week 3 Kickoff)
- Submit **Week 2 Write-up** on Infotact (`16 Dec – 22 Dec`) and present the Mid-Review demo.
- **Week 3 Kickoff:** Apply 2–4 step DDIM / consistency distillation + history noise augmentation in `ml_pipeline/` and begin hooking the distilled model into `backend/video_track.py`.
