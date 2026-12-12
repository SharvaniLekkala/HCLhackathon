# reading processed tables, checking sensor health, and managing sqlite approvals and audit log
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import get_cfg, get_path, parse_ts
from src.schemas import Case, CycleResult, Decision, SensorCheck

SENSORS = ["temperature_c", "vibration_mm_s", "pressure_psi", "rpm", "motor_current_a"]
DIRS = {"temperature_c": 1, "vibration_mm_s": 1, "motor_current_a": 1, "rpm": -1, "pressure_psi": -1}
CACHE = {}


# loading processed parquet tables once into memory
def _table(name):
    if name not in CACHE:
        pdir = get_path(get_cfg()["data"]["processed_dir"])
        CACHE[name] = pd.read_parquet(pdir / f"{name}.parquet")
    return CACHE[name]


# returning static machine metadata
def get_assets():
    return _table("assets").copy()


# returning latest feature row per machine at or before as_of
def get_features_at(as_of):
    cutoff = parse_ts(as_of)
    df = _table("features")
    sub = df[df["timestamp"] <= cutoff]
    if sub.empty:
        return sub.copy()
    idx = sub.groupby("machine_id")["timestamp"].idxmax()
    return sub.loc[idx].sort_values("machine_id").reset_index(drop=True)


# returning feature history for one machine over the last N days
def get_history(machine_id, as_of, days=14):
    cutoff = parse_ts(as_of)
    start = cutoff - pd.Timedelta(days=int(days))
    df = _table("features")
    mask = (df["machine_id"] == machine_id) & (df["timestamp"] >= start) & (df["timestamp"] <= cutoff)
    return df[mask].sort_values("timestamp").reset_index(drop=True)


# returning non-failure work orders for one machine up to as_of
def get_work_orders(machine_id, as_of, days=90):
    cutoff = parse_ts(as_of)
    start = cutoff - pd.Timedelta(days=int(days))
    df = _table("maintenance_clean")
    mask = (df["machine_id"] == machine_id) & (df["record_type"] != "Failure") & (df["event_timestamp"] >= start) & (df["event_timestamp"] <= cutoff)
    return df[mask].sort_values("event_timestamp").reset_index(drop=True)


# returning failure events strictly at or before as_of
def get_failures(as_of):
    cutoff = parse_ts(as_of)
    df = _table("failure_events")
    return df[df["failure_time"] <= cutoff].sort_values("failure_time").reset_index(drop=True)


# summarizing gaps, missingness, and stale open work orders up to as_of
def get_data_health(as_of):
    cutoff = parse_ts(as_of)
    df = _table("features")
    sub = df[df["timestamp"] <= cutoff]
    backlog = _table("open_backlog")
    open_sub = backlog[backlog["opened_at"] <= cutoff].copy()

    stale_count = 0
    if not open_sub.empty:
        ages = (cutoff - open_sub["opened_at"]).dt.total_seconds() / 86400.0
        stale_count = int((ages > 49).sum())

    if sub.empty:
        return {"as_of": cutoff.isoformat(), "total_readings": 0, "gap_count": 0, "gap_pct": 0.0, "open_wo_count": len(open_sub), "stale_wo_count": stale_count, "mean_data_confidence": 0.0}

    latest = get_features_at(cutoff)
    return {
        "as_of": cutoff.isoformat(),
        "total_readings": int(len(sub)),
        "gap_count": int(sub["is_gap"].sum()),
        "gap_pct": round(100.0 * float(sub["is_gap"].mean()), 2),
        "open_wo_count": int(len(open_sub)),
        "stale_wo_count": stale_count,
        "mean_data_confidence": round(float(latest["data_confidence"].mean()), 3) if not latest.empty else 0.0,
    }


# checking whether elevated z-scores indicate real degradation, sensor fault, or plant/load effect
def check_sensor(rows, plant_rows):
    if rows.empty:
        return SensorCheck(verdict="unclear", evidence=["No sensor data available."])

    last = rows.sort_values("timestamp").iloc[-1]
    z_vals = {}
    off = []
    for s in SENSORS:
        v = last.get(f"z_{s}")
        if pd.notna(v):
            z_vals[s] = float(v)
            if DIRS[s] * float(v) > 2.0:
                off.append(s)

    # rule 1: 3 or more sensors deviating in failure direction means real degradation
    if len(off) >= 3:
        return SensorCheck(verdict="likely_real_degradation", evidence=[f"{len(off)} sensors ({', '.join(off)}) shifted in failure direction."])

    # rule 2: suspect stuck sensor or single isolated spike
    if bool(last.get("sensor_suspect", False)):
        return SensorCheck(verdict="likely_sensor_issue", evidence=["Suspect stuck/impossible sensor behavior; measure with handheld — SERVICE-BULLETIN-2026-07."], suspect_sensors=off)

    high = [s for s, v in z_vals.items() if abs(v) > 3.0]
    if len(high) == 1 and all(abs(v) <= 2.0 for s, v in z_vals.items() if s != high[0]):
        return SensorCheck(verdict="likely_sensor_issue", evidence=[f"Only {high[0]} exceeds 3 sigma; check calibration — SERVICE-BULLETIN-2026-07."], suspect_sensors=high)

    # rule 3: >= 50% of machines in the same plant shifted together
    if not plant_rows.empty:
        same_p = plant_rows[plant_rows["plant"] == last["plant"]]
        if len(same_p) >= 2:
            for s in SENSORS:
                vals = same_p[f"z_{s}"].dropna()
                if len(vals) >= 2 and s in z_vals:
                    if (vals > 1.5).mean() >= 0.5 and z_vals[s] > 1.5:
                        return SensorCheck(verdict="likely_load_or_ambient", evidence=[f"Over 50% of machines in {last['plant']} shifted up on {s}."])

    # rule 4: surge in last 24h while load-adjusted z stays small
    if float(last.get("surges_24h", 0) or 0) > 0 and z_vals and max(abs(v) for v in z_vals.values()) <= 2.0:
        return SensorCheck(verdict="likely_load_or_ambient", evidence=["Recent production surge with small load-adjusted residuals."])

    return SensorCheck(verdict="unclear", evidence=["Readings are within normal limits or show single-channel drift."])


# opening sqlite connection for cycles, cases, work orders, and audit log
def _db():
    env_p = os.getenv("DB_PATH", "").strip()
    path = Path(env_p) if env_p else get_path(get_cfg()["api"]["db_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("CREATE TABLE IF NOT EXISTS cycles (id INTEGER PRIMARY KEY AUTOINCREMENT, as_of TEXT, json TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS cases (case_id TEXT PRIMARY KEY, machine_id TEXT, status TEXT, json TEXT, approvals_json TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS work_orders (wo_id TEXT PRIMARY KEY, case_id TEXT, machine_id TEXT, action TEXT, created_at TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS audit_log (id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, actor TEXT, event TEXT, payload TEXT, prev_hash TEXT, hash TEXT)")
    con.commit()
    return con


# hashing previous hash + payload with sha256
def _sha(prev_hash, payload):
    return hashlib.sha256((prev_hash + payload).encode("utf-8")).hexdigest()


# appending a tamper-evident audit entry
def add_audit(actor, event, data):
    with closing(_db()) as con, con:
        con.execute("BEGIN IMMEDIATE")
        _append_audit(con, actor, event, data)


def _append_audit(con, actor, event, data):
    """Append using the caller's write transaction so audit links cannot race."""
    row = con.execute("SELECT hash FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
    prev_h = row["hash"] if row else "GENESIS"
    payload = json.dumps(data, sort_keys=True, default=str)
    h = _sha(prev_h, payload)
    con.execute("INSERT INTO audit_log (at, actor, event, payload, prev_hash, hash) VALUES (?, ?, ?, ?, ?, ?)", (datetime.now(timezone.utc).isoformat(), actor, event, payload, prev_h, h))


# verifying every link in the sha256 audit chain
def check_audit_chain():
    con = _db()
    rows = con.execute("SELECT payload, prev_hash, hash FROM audit_log ORDER BY id ASC").fetchall()
    con.close()
    prev_h = "GENESIS"
    for r in rows:
        if r["prev_hash"] != prev_h or _sha(r["prev_hash"], r["payload"]) != r["hash"]:
            return False
        prev_h = r["hash"]
    return True


def list_audit():
    con = _db()
    rows = con.execute("SELECT id, at, actor, event, payload, prev_hash, hash FROM audit_log ORDER BY id DESC LIMIT 100").fetchall()
    con.close()
    return {"chain_valid": check_audit_chain(), "entries": [dict(r) for r in rows]}


# saving a decision cycle and its pending cases into sqlite
def save_cycle(cycle):
    with closing(_db()) as con, con:
        con.execute("BEGIN IMMEDIATE")
        for c in cycle.cases:
            con.execute("INSERT INTO cases (case_id, machine_id, status, json, approvals_json) VALUES (?, ?, ?, ?, ?) ON CONFLICT(case_id) DO NOTHING", (c.case_id, c.machine_id, c.status, c.model_dump_json(), "[]"))
        cycle.cases = [Case.model_validate_json(con.execute("SELECT json FROM cases WHERE case_id = ?", (c.case_id,)).fetchone()["json"]) for c in cycle.cases]
        con.execute("INSERT INTO cycles (as_of, json) VALUES (?, ?)", (parse_ts(cycle.as_of).isoformat(), cycle.model_dump_json()))
        _append_audit(con, "system", "cycle_run", {"as_of": cycle.as_of.isoformat(), "cases": len(cycle.cases), "safe_mode": cycle.safe_mode})


def load_latest_cycle(as_of=None, safe_mode=None):
    with closing(_db()) as con:
        if as_of is None:
            rows = con.execute("SELECT json FROM cycles ORDER BY id DESC")
        else:
            rows = con.execute("SELECT json FROM cycles WHERE as_of = ? ORDER BY id DESC", (parse_ts(as_of).isoformat(),))
        for row in rows:
            cycle = CycleResult.model_validate_json(row["json"])
            if safe_mode is None or cycle.safe_mode == safe_mode:
                for idx, case in enumerate(cycle.cases):
                    saved = con.execute("SELECT json FROM cases WHERE case_id = ?", (case.case_id,)).fetchone()
                    if saved:
                        cycle.cases[idx] = Case.model_validate_json(saved["json"])
                return cycle
    return None


def list_cases(as_of=None):
    con = _db()
    rows = con.execute("SELECT json, approvals_json, status FROM cases ORDER BY case_id DESC").fetchall()
    con.close()
    out = []
    for r in rows:
        c = json.loads(r["json"])
        if as_of is not None and parse_ts(c["as_of"]) != parse_ts(as_of):
            continue
        c["status"] = r["status"]
        c["approvals"] = json.loads(r["approvals_json"])
        out.append(c)
    return out


# applying human decision while enforcing role and 2-person approval rules
def save_decision(case_id, dec):
    dec = Decision.model_validate(dec)
    if dec.role == "operator":
        raise PermissionError("Operators cannot approve, reject, or edit cases.")

    with closing(_db()) as con, con:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute("SELECT json, approvals_json, status FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        if not row:
            raise KeyError(f"Case {case_id} not found")

        c = Case.model_validate_json(row["json"])
        approvals = json.loads(row["approvals_json"])
        if row["status"] != "pending_approval":
            raise ValueError(f"Case {case_id} is already {row['status']}.")
        if dec.decision in ("reject", "edit") and not (dec.reason_code and dec.reason_code.strip()):
            raise ValueError("reason_code is required for reject or edit.")

        if dec.decision == "approve":
            if c.required_role == "manager" and dec.role not in ("manager", "admin"):
                raise PermissionError("High-criticality cases require manager or admin role.")
            if any(a["user"] == dec.user for a in approvals):
                raise ValueError(f"User {dec.user} already approved {case_id}.")

            approvals.append({"user": dec.user, "role": dec.role, "note": dec.note, "at": datetime.now(timezone.utc).isoformat()})
            if len(approvals) >= c.approvals_needed:
                new_status = "work_order_created"
                action = c.plan_item.action if c.plan_item else "inspect"
                con.execute("INSERT INTO work_orders (wo_id, case_id, machine_id, action, created_at) VALUES (?, ?, ?, ?, ?)", (f"WO-{case_id}", case_id, c.machine_id, action, datetime.now(timezone.utc).isoformat()))
            else:
                new_status = "pending_approval"
        elif dec.decision == "reject":
            new_status = "rejected"
        else:
            new_status = "edited"

        c.status = new_status
        con.execute("UPDATE cases SET status = ?, json = ?, approvals_json = ? WHERE case_id = ?", (new_status, c.model_dump_json(), json.dumps(approvals), case_id))
        _append_audit(con, dec.user, f"case_{dec.decision}", {"case_id": case_id, "machine_id": c.machine_id, "role": dec.role, "status": new_status})
        return dict(c.model_dump(mode="json"), approvals=approvals)
