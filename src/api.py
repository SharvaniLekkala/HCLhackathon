# exposing fastapi endpoints for fleet risk, machine history, cycles, approvals, what-if, and copilot
import math
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.config import get_cfg, is_safe_mode, parse_ts
from src.diagnosis import ask_copilot
from src.planner import run_cycle, run_whatif
from src.schemas import CopilotRequest, Decision, WhatIfScenario
from src.scoring import score_fleet, score_machine
from src.store import get_data_health, get_failures, get_history, get_work_orders, list_audit, list_cases, load_latest_cycle, save_cycle, save_decision

app = FastAPI(title="Intelligent Factory Reliability API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# picking default replay timestamp when as_of is not passed
def _stamp(as_of):
    value = get_cfg()["api"]["default_as_of"] if as_of is None else as_of
    try:
        return parse_ts(value).isoformat()
    except (ValueError, TypeError, OverflowError):
        raise HTTPException(status_code=422, detail="as_of must be a valid replay timestamp.")


# converting dataframe rows into json-safe dicts
def _clean_rows(df):
    out = []
    for rec in df.to_dict(orient="records"):
        row = {}
        for k, v in rec.items():
            if hasattr(v, "isoformat"):
                row[k] = v.isoformat()
            elif isinstance(v, float) and math.isnan(v):
                row[k] = None
            else:
                row[k] = v
        out.append(row)
    return out


@app.get("/health")
def health():
    return {"status": "ok", "safe_mode": is_safe_mode()}


@app.get("/api/fleet")
def fleet(as_of: str | None = None):
    return score_fleet(_stamp(as_of))


@app.get("/api/machines/{machine_id}")
def machine_detail(machine_id: str, as_of: str | None = None):
    s = _stamp(as_of)
    try:
        risk = score_machine(machine_id, s)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Machine {machine_id} not found")
    fails = get_failures(s)
    fails = fails[fails["machine_id"] == machine_id]
    return {
        "risk": risk,
        "history": _clean_rows(get_history(machine_id, s, days=14)),
        "work_orders": _clean_rows(get_work_orders(machine_id, s, days=90)),
        "failures": _clean_rows(fails),
    }


@app.post("/api/cycle")
def trigger_cycle(as_of: str | None = None):
    cy = run_cycle(_stamp(as_of))
    save_cycle(cy)
    return cy


@app.get("/api/cycle/latest")
def latest_cycle(as_of: str | None = None):
    stamp = _stamp(as_of)
    cy = load_latest_cycle(stamp, safe_mode=is_safe_mode())
    if cy is None:
        cy = run_cycle(stamp)
        save_cycle(cy)
    return cy


@app.get("/api/cases")
def cases(as_of: str | None = None):
    return list_cases(_stamp(as_of) if as_of is not None else None)


@app.post("/api/cases/{case_id}/decision")
def decide(case_id: str, dec: Decision):
    try:
        return save_decision(case_id, dec)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/whatif")
def whatif(scenario: WhatIfScenario, as_of: str | None = None):
    cy = latest_cycle(as_of)
    return run_whatif(cy, scenario)


@app.post("/api/copilot")
def copilot(req: CopilotRequest):
    try:
        return ask_copilot(req)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Machine {req.machine_id} not found")


@app.get("/api/data-health")
def data_health(as_of: str | None = None):
    return get_data_health(_stamp(as_of))


@app.get("/api/audit")
def audit():
    return list_audit()
