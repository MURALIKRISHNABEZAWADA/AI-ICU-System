# AGENTS.md

## Cursor Cloud specific instructions

### Product

Single-process **AI ICU Early Warning System**: FastAPI + XGBoost serves REST/WebSocket APIs and the static dashboard at `/`. No database, Docker compose, or Node.js app in this workspace clone.

### Dependencies

See [README.md](README.md) Quick Start. Package manager is **pip** only (`backend/requirements.txt`). Python **3.12** on the VM works with pinned deps; README targets 3.11.

### Model artefacts (important)

Bundled pickles under `models/` may fail to load after a Python/numpy version change (`ModuleNotFoundError: numpy._core` or similar). Retrain once before starting the server:

```bash
cd backend && python3 -c "from model import train_model; train_model()"
```

This regenerates `models/*.pkl` and `data/icu_dataset.csv` if needed. Training is fast (~seconds) on synthetic data.

### Run the application

From repo root:

```bash
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

- API docs: http://localhost:8000/docs
- Dashboard: http://localhost:8000/
- Health: `GET http://localhost:8000/health`

Use a **tmux** session for long-running uvicorn (e.g. session name `icu-api-server`). The frontend hardcodes `http://localhost:8000` for API/WebSocket URLs.

### Tests and lint

- **Tests:** README documents `pytest ../tests/ -v` from `backend/`, but the `tests/` directory is not in this checkout. API smoke checks: `curl` against `/health`, `/simulate/ward`, and `POST /predict` (see README example body).
- **Lint:** No project linter or formatter config (no ruff/black/flake8/mypy). Nothing to run unless you add tooling.

### Workspace gaps vs README

Missing here: `Dockerfile`, `docker-compose.yml`, `tests/`, `.github/workflows/`, `frontend/app.js`, `frontend/style.css`. Use `frontend/index.html` (served by uvicorn), not root `index.html` (references missing assets).

### Optional

Chart.js loads from CDN in the dashboard; outbound network needed for charts. No required environment variables.
