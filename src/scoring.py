# loading trained models saved by notebooks/training.ipynb and scoring machines as of a replay timestamp
import json

import joblib
import numpy as np
import pandas as pd

from src.config import get_cfg, get_path, is_safe_mode, parse_ts
from src.schemas import MachineRisk, Reason
from src.store import check_sensor, get_features_at, get_history

SENSORS = ["temperature_c", "vibration_mm_s", "pressure_psi", "rpm", "motor_current_a"]
CAT_COLS = ["machine_type", "business_criticality", "plant"]


# building 20-dim pre-failure signature vector for similar-failure search
def signature_vector(row):
    vec = []
    for s in SENSORS:
        for col in [f"z_{s}", f"z_{s}_mean_24h", f"z_{s}_mean_48h", f"z_{s}_mean_7d"]:
            val = row.get(col)
            vec.append(0.0 if val is None or pd.isna(val) else float(val))
    return vec


# picking newest saved model whose train_end + 7 days <= as_of (honest replay rule)
def pick_model(as_of):
    if is_safe_mode():
        return None
    reg_file = get_path("artifacts/models/registry.json")
    if not reg_file.exists():
        return None
    reg = json.loads(reg_file.read_text(encoding="utf-8"))
    cutoff = parse_ts(as_of)

    eligible = []
    for b in reg["bundles"]:
        if parse_ts(b["train_end"]) + pd.Timedelta(days=7) <= cutoff:
            eligible.append(b)
    if not eligible:
        return None

    chosen = max(eligible, key=lambda b: parse_ts(b["train_end"]))
    return joblib.load(get_path(chosen["path"]))


# converting feature name and value into plain english reason text
def _reason_text(feat, val):
    if val is None or pd.isna(val):
        return f"{feat} contributed to risk"
    if feat.startswith("z_"):
        return f"{feat.replace('_', ' ')} is {val:+.2f} sigma vs baseline"
    if feat == "composite":
        return f"multi-sensor composite is {val:+.2f} sigma"
    return f"{feat.replace('_', ' ')} = {val:.2f}"


# preparing one-row dataframe matching model feature columns
def _prep_row(row, cols):
    df = pd.DataFrame([row])[cols].copy()
    for c in CAT_COLS:
        if c in df.columns:
            df[c] = df[c].astype("category")
    return df


# scoring a single machine row into MachineRisk
def _score_row(row, plant_df, bundle, prev_row=None):
    mid = str(row["machine_id"])
    stamp = pd.Timestamp(row["timestamp"]).to_pydatetime()
    hist = get_history(mid, stamp, days=3)
    if hist.empty:
        hist = pd.DataFrame([row])
    sensor_chk = check_sensor(hist, plant_df)

    if bundle is not None:
        x = _prep_row(row, bundle["features"])
        p3 = float(bundle["horizons"][3]["cal"].transform(bundle["horizons"][3]["model"].predict_proba(x)[:, 1])[0])
        p7 = float(bundle["horizons"][7]["cal"].transform(bundle["horizons"][7]["model"].predict_proba(x)[:, 1])[0])
        p14 = float(bundle["horizons"][14]["cal"].transform(bundle["horizons"][14]["model"].predict_proba(x)[:, 1])[0])
        p7_low, p7_high = max(0.0, p7 - 0.08), min(1.0, p7 + 0.08)

        # getting native lightgbm feature contributions
        contribs = bundle["horizons"][7]["model"].predict(x, pred_contrib=True)[0][:-1]
        top_idx = np.argsort(np.abs(contribs))[::-1][:4]
        reasons = []
        for idx in top_idx:
            fn = bundle["features"][idx]
            fv = row.get(fn)
            fv_num = None if fv is None or pd.isna(fv) or isinstance(fv, str) else float(fv)
            reasons.append(Reason(feature=fn, value=fv_num, contribution=round(float(contribs[idx]), 4), text=_reason_text(fn, fv_num)))

        th = bundle["thresholds"]
        prev_p7 = 0.0
        if prev_row is not None:
            xp = _prep_row(prev_row, bundle["features"])
            prev_p7 = float(bundle["horizons"][7]["cal"].transform(bundle["horizons"][7]["model"].predict_proba(xp)[:, 1])[0])

        # Calibration can produce a zero quantile threshold. Zero probability
        # must still mean no alert, rather than making every asset urgent.
        if (p3 > 0.0 and p3 >= th["urgent_h3"]) or (p7 > 0.0 and p7 >= min(0.85, th["warning"] * 1.4)):
            level = "Urgent"
        elif p7 > 0.0 and p7 >= th["warning"] and prev_p7 >= th["watch"]:
            level = "Warning"
        elif p7 > 0.0 and p7 >= th["watch"]:
            level = "Watch"
        else:
            level = "Normal"

        m_name, m_ver = bundle["name"], bundle["version"]
    else:
        # falling back to simple composite detector in safe mode or week 1
        comp = float(row["composite"]) if pd.notna(row.get("composite")) else 0.0
        p7 = float(np.clip(1.0 / (1.0 + np.exp(-(comp - 6.0) / 3.0)), 0.01, 0.99))
        p3 = float(np.clip(p7 * 0.65, 0.01, 0.99))
        p14 = float(np.clip(p7 * 1.25, 0.01, 0.99))
        p7_low, p7_high = max(0.0, p7 - 0.12), min(1.0, p7 + 0.12)

        n_off = int(row.get("n_sensors_off", 0) or 0)
        if comp > 10.0 or n_off >= 4:
            level = "Urgent"
        elif n_off >= 3 or comp > 6.0:
            level = "Warning"
        elif comp > 2.5:
            level = "Watch"
        else:
            level = "Normal"

        pairs = [(f"z_{s}", float(row[f"z_{s}"])) for s in SENSORS if pd.notna(row.get(f"z_{s}"))]
        pairs.sort(key=lambda p: abs(p[1]), reverse=True)
        reasons = [Reason(feature=k, value=round(v, 2), contribution=round(abs(v) * 0.1, 3), text=_reason_text(k, v)) for k, v in pairs[:4]]
        m_name, m_ver = "tier_a", "tier-a-v1"

    if level == "Urgent":
        band = "within 3 days"
    elif level == "Warning":
        band = "3-7 days"
    elif level == "Watch" or p14 >= 0.35:
        band = "7-14 days"
    else:
        band = "not expected within 14 days"

    return MachineRisk(
        machine_id=mid,
        plant=str(row["plant"]),
        machine_type=str(row["machine_type"]),
        criticality=str(row["business_criticality"]),
        age_years=int(row["age_years"]),
        as_of=stamp,
        risk_h3=round(p3, 4),
        risk_h7=round(p7, 4),
        risk_h14=round(p14, 4),
        risk_h7_low=round(min(p7_low, p7), 4),
        risk_h7_high=round(max(p7_high, p7), 4),
        alert_level=level,
        lead_time_band=band,
        top_reasons=reasons,
        data_confidence=round(float(row.get("data_confidence", 1.0)), 3),
        sensor_check=sensor_chk,
        model_name=m_name,
        model_version=m_ver,
    )


# scoring all 80 machines at timestamp as_of
def score_fleet(as_of):
    cutoff = parse_ts(as_of)
    latest = get_features_at(cutoff)
    if latest.empty:
        return []
    prev = get_features_at(cutoff - pd.Timedelta(hours=6))
    prev_map = {str(r["machine_id"]): r for _, r in prev.iterrows()} if not prev.empty else {}
    bundle = pick_model(cutoff)

    out = []
    for _, row in latest.iterrows():
        out.append(_score_row(row, latest, bundle, prev_map.get(str(row["machine_id"]))))
    return sorted(out, key=lambda r: r.risk_h7, reverse=True)


# scoring one machine at timestamp as_of
def score_machine(machine_id, as_of):
    cutoff = parse_ts(as_of)
    latest = get_features_at(cutoff)
    sub = latest[latest["machine_id"] == machine_id]
    if sub.empty:
        raise KeyError(f"Machine {machine_id} not found")
    prev = get_features_at(cutoff - pd.Timedelta(hours=6))
    prev_sub = prev[prev["machine_id"] == machine_id]
    prev_row = prev_sub.iloc[0] if not prev_sub.empty else None
    return _score_row(sub.iloc[0], latest, pick_model(cutoff), prev_row)
