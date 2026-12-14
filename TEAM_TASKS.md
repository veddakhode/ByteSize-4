# WorldForge — Team Daily Task Board

Check your branch's section below every day before starting work.
**Infotact Rules Reminder:**
- Push at least **1 meaningful commit (50+ changed characters)** every day on **your own assigned branch**.
- Never push directly to `main` — open a Pull Request when your feature is ready.
- Wait for green **GitHub Actions CI** checks before requesting a merge.

---

## Team Branches
- **Ved (`veddakhode`):** `feat/frontend-ui` — `frontend/`
- **Simhadri:** `feat/simhadri-backend` — `backend/`
- **Indhu (`indhureddy-24`):** `feature/backend` — `backend/`
- **Aswini (`aswiniram05`):** `feature/aswini` — `ml_pipeline/`

---

## Week 1 Wrap-Up & Week 2 Kickoff

### Dec 14 (Day 6)
- **Ved (`feat/frontend-ui`):** Arrow-key mapping, clickable D-pad controls, `<15ms` RTT target indicator. *(Done)*
- **Simhadri (`feat/simhadri-backend`):** Add 3–5s `disconnected` recovery grace period in `backend/main.py` before peer cleanup.
- **Indhu (`feature/backend`):** Add `reset()` method to `WorldTrack` in `backend/video_track.py` and wire `"RESET"` in `backend/main.py`.
- **Aswini (`feature/aswini`):** VAE latent decoding & reconstruction validation in `ml_pipeline/WorldForge_ML_Pipeline_ipynb.ipynb`. *(Done)*

### Dec 15 (Day 7 — Last Day of Week 1 on Infotact)
- **Ved (`feat/frontend-ui`):** End-to-end WebRTC + DataChannel integration check + submit **Week 1 Write-up** on Infotact.
- **Simhadri (`feat/simhadri-backend`):** Add `/stats` or health telemetry (active peer count) in `backend/main.py` + open PR.
- **Indhu (`feature/backend`):** Add unit/smoke test script for `WorldTrack` actions & `reset()` + open PR.
- **Aswini (`feature/aswini`):** Start **Action-Conditioned DiT** model skeleton notebook in `ml_pipeline/` (or add DiT conditioning blocks) for Week 2.

### Dec 16 – Dec 22 (Week 2 — Mid-Review Prep)
- **Frontend & Backend:** Verify `<15ms` DataChannel latency with live `W/A/S/D` movement and prepare Mid-Review demo.
- **ML Pipeline:** Train compact Action-Conditioned DiT on Colab/Kaggle free T4 GPU; verify `A` vs `D` controllability and 30-frame coherence.
