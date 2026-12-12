# Intelligent Factory Reliability

FastAPI and React application for replaying risk scores, retrieving engineering guidance, and reviewing maintenance plans for 80 factory assets. Processed data and trained models are included.

## Run locally

Use Python 3.11+ and Node.js 20+.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
# Empty QDRANT_URL selects an in-memory index; no Qdrant server is needed.
$env:QDRANT_URL = ''
.venv/Scripts/python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open http://localhost:5173. API documentation is at http://localhost:8000/docs. The default replay clock is September 21, 2026, 12:00 IST. Timestamps with offsets are converted to IST; timestamps without offsets are interpreted as IST.

Optional environment variables:

- `GOOGLE_API_KEY`: enables Gemini; without it, diagnoses and copilot use local templates.
- `QDRANT_URL`: remote Qdrant endpoint; empty uses memory. If unset, localhost:6333 is tried before falling back to memory.
- `DB_PATH`: SQLite database path; defaults to `artifacts/app.db`.
- `SAFE_MODE=1`: uses fallback scoring and local diagnosis templates.

For containers, run `docker compose up --build`, then open http://localhost:5173. SQLite data is persisted under `artifacts/db/`.

## Verify

```powershell
.venv/Scripts/python.exe -m pytest -q
cd frontend
npm ci
npm run build
npm audit
```

Tests isolate SQLite state in temporary directories and disable external Qdrant and Gemini calls. The scikit-learn version is pinned to match the bundled models.

## Corrected workflows

- Replay cycle caches match the requested timestamp and safe-mode setting. Cases and what-if plans can be requested for the same replay clock.
- Rerunning a cycle preserves existing decisions. Case IDs include the full replay timestamp and machine ID.
- Decision payloads validate role, action, and nonblank user. Approval writes, work orders, and audit entries commit atomically; duplicate approvers and decisions on closed cases are rejected.
- Repairs respect spare stock, and blocked urgent assets retain their manager escalation. What-if results report removed jobs and shift changes; zero demand change preserves base costs.
- The UI displays all fleet assets and plan items, shows the simulated plan, and waits for case creation before fetching approvals.

The role selector is a demo input; deployment requires a trusted authentication layer that supplies user identity and roles.
