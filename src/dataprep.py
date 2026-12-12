# cleaning raw csv files, building walk-forward baseline, features, and failure labels
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import get_cfg, get_path, parse_ts

SENSORS = ["temperature_c", "vibration_mm_s", "pressure_psi", "rpm", "motor_current_a"]
DIRS = {"temperature_c": 1, "vibration_mm_s": 1, "motor_current_a": 1, "rpm": -1, "pressure_psi": -1}


# loading and cleaning raw sensor csv without imputing missing cells
def clean_sensors(df1):
    cols = [c for c in df1.columns if c != "reading_id"]
    df1 = df1.drop_duplicates(subset=cols, keep="first").copy()

    # quarantining conflicting readings at the same machine and timestamp
    bad = df1.duplicated(subset=["machine_id", "timestamp"], keep=False)
    quarantine = df1[bad].copy()
    quarantine["reason"] = "conflicting_duplicate"
    df1 = df1[~bad].copy()

    # building static machine table
    assets = df1.groupby("machine_id", as_index=False)[["plant", "machine_type", "age_years", "business_criticality"]].first()
    assets = assets.sort_values("machine_id").reset_index(drop=True)

    # aligning every machine onto the complete 6-hour grid
    grid = pd.date_range(df1["timestamp"].min(), df1["timestamp"].max(), freq="6h")
    full_idx = pd.MultiIndex.from_product([assets["machine_id"], grid], names=["machine_id", "timestamp"])
    df1 = df1.set_index(["machine_id", "timestamp"]).reindex(full_idx).reset_index()
    df1["is_gap"] = df1["reading_id"].isna()

    # restoring static asset columns onto gap rows
    df1 = df1.drop(columns=["plant", "machine_type", "age_years", "business_criticality"]).merge(assets, on="machine_id", how="left")
    df1["is_surge"] = df1["load_fraction"].fillna(0) > 1.0
    df1["temp_missing"] = df1["temperature_c"].isna()
    df1["vib_missing"] = df1["vibration_mm_s"].isna()
    df1 = df1.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)

    # flagging stuck values (>= 8 identical readings in a row) or impossible rpm/current
    stuck = pd.Series(False, index=df1.index)
    for col in SENSORS:
        changed = df1[col].isna() | (df1[col] != df1.groupby("machine_id")[col].shift(1))
        run_len = df1.groupby(changed.cumsum()).cumcount() + 1
        stuck = stuck | (df1[col].notna() & (run_len >= 8))

    df1["sensor_suspect"] = stuck | ((df1["rpm"] < 100) & (df1["motor_current_a"] > 10))
    return df1, quarantine, assets


# cleaning maintenance csv and extracting failures and open backlog
def clean_maintenance(df2, data_end):
    for col in ["record_type", "component", "severity", "status", "technician_observation"]:
        df2[col] = df2[col].fillna("").astype(str).str.strip()

    df2["tech_missing"] = df2["technician_id"].isna()
    bad_notes = "no unusual sound|no component failure confirmed|did not reproduce"
    df2["note_conflicts_record"] = (df2["record_type"] == "Failure") & df2["technician_observation"].str.lower().str.contains(bad_notes)

    fails = df2[df2["record_type"] == "Failure"].sort_values(["machine_id", "event_timestamp"]).copy()
    fails["is_repeat"] = fails.duplicated("machine_id", keep="first")
    fails = fails.rename(columns={"record_id": "event_id", "event_timestamp": "failure_time", "recorded_cost_inr": "cost_inr"})
    fails = fails[["event_id", "machine_id", "failure_time", "component", "severity", "downtime_hours", "cost_inr", "is_repeat"]]
    fails = fails.sort_values(["failure_time", "machine_id"]).reset_index(drop=True)

    open_wo = df2[(df2["status"] == "Open") & (df2["record_type"] != "Failure")].copy()
    open_wo["age_days_at_end"] = (data_end - open_wo["event_timestamp"]).dt.total_seconds() / 86400.0
    open_wo["is_stale"] = open_wo["age_days_at_end"] > 49
    backlog = open_wo[["record_id", "machine_id", "event_timestamp", "component", "severity", "age_days_at_end", "is_stale"]].rename(columns={"event_timestamp": "opened_at"})
    return df2, fails, backlog.sort_values("opened_at").reset_index(drop=True)


# fitting one robust huber regressor and computing mad residual scale
def _fit_huber(train_df, col, preds):
    x = train_df[preds].to_numpy()
    y = train_df[col].to_numpy()
    model = make_pipeline(StandardScaler(), HuberRegressor(max_iter=100, tol=1e-3))
    model.fit(x, y)
    res = y - model.predict(x)
    mad = float(np.median(np.abs(res - np.median(res))))
    scale = max(1.4826 * mad, 1e-3)
    return model, scale


# computing weekly walk-forward expected values and z-scores without future leakage
def add_baseline(df1, fails):
    for col in SENSORS:
        df1[f"expected_{col}"] = np.nan
        df1[f"scale_{col}"] = np.nan
        df1[f"z_{col}"] = np.nan

    refits = pd.date_range(df1["timestamp"].min(), df1["timestamp"].max(), freq="7D")
    usable = (~df1["is_gap"]) & (~df1["sensor_suspect"])

    for r_date in refits:
        win = (df1["timestamp"] >= r_date) & (df1["timestamp"] < r_date + pd.Timedelta(days=7))
        hist = (df1["timestamp"] < r_date) & usable
        if not hist.any():
            continue

        # excluding 14 days before and 7 days after failures already known before r_date
        for _, f in fails[fails["failure_time"] < r_date].iterrows():
            near = (df1["machine_id"] == f["machine_id"]) & df1["timestamp"].between(
                f["failure_time"] - pd.Timedelta(days=14), f["failure_time"] + pd.Timedelta(days=7)
            )
            hist = hist & (~near)

        h_df = df1[hist]
        for col in SENSORS:
            preds = ["load_fraction"] if col == "rpm" else ["load_fraction", "rpm"]
            type_cache = {}

            for mid, grp in df1[win].groupby("machine_id"):
                own = h_df[h_df["machine_id"] == mid][preds + [col]].dropna()
                mtype = grp["machine_type"].iloc[0]

                if len(own) >= 40:
                    fit_res = _fit_huber(own, col, preds)
                else:
                    if mtype not in type_cache:
                        pooled = h_df[h_df["machine_type"] == mtype][preds + [col]].dropna()
                        type_cache[mtype] = _fit_huber(pooled, col, preds) if len(pooled) >= 15 else None
                    fit_res = type_cache[mtype]

                if fit_res is None:
                    continue
                model, scale = fit_res
                ok = grp[preds].notna().all(axis=1)
                idx = grp.index[ok]
                exp = model.predict(grp.loc[idx, preds].to_numpy())
                df1.loc[idx, f"expected_{col}"] = exp
                df1.loc[idx, f"scale_{col}"] = scale
                df1.loc[idx, f"z_{col}"] = (df1.loc[idx, col] - exp) / scale

    return df1


# building causal rolling, agreement, data quality, and maintenance history features
def add_features(df1, df2, fails):
    g = df1.groupby("machine_id", sort=False)

    # computing rolling deviation means, ewma, and 48h difference per sensor
    for col in SENSORS:
        zc = f"z_{col}"
        df1[f"{zc}_mean_24h"] = g[zc].transform(lambda s: s.rolling(4, min_periods=1).mean())
        df1[f"{zc}_mean_48h"] = g[zc].transform(lambda s: s.rolling(8, min_periods=1).mean())
        df1[f"{zc}_mean_7d"] = g[zc].transform(lambda s: s.rolling(28, min_periods=1).mean())
        df1[f"{zc}_ewma"] = g[zc].transform(lambda s: s.ewm(span=8, min_periods=1, ignore_na=True).mean())
        df1[f"{zc}_diff_48h"] = df1[zc] - g[zc].shift(8)

    # combining sensor z-scores in failure direction
    z_cols = [f"z_{c}" for c in SENSORS]
    df1["composite"] = 0.0
    df1["n_sensors_off"] = 0
    for col in SENSORS:
        signed = df1[f"z_{col}"] * DIRS[col]
        df1["composite"] = df1["composite"] + signed.fillna(0.0)
        df1["n_sensors_off"] = df1["n_sensors_off"] + (signed > 2.0).fillna(False).astype(int)
    df1.loc[df1[z_cols].isna().all(axis=1), "composite"] = np.nan

    # computing surges and missingness confidence
    df1["_miss"] = df1[SENSORS].isna().mean(axis=1)
    g = df1.groupby("machine_id", sort=False)
    df1["surges_24h"] = g["is_surge"].transform(lambda s: s.astype(float).rolling(4, min_periods=1).sum())
    df1["surges_7d"] = g["is_surge"].transform(lambda s: s.astype(float).rolling(28, min_periods=1).sum())
    df1["missing_24h"] = g["_miss"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    df1["missing_7d"] = g["_miss"].transform(lambda s: s.rolling(28, min_periods=1).mean())
    df1["data_confidence"] = np.clip(1.0 - 0.5 * df1["missing_7d"] - 0.3 * df1["missing_24h"], 0.0, 1.0)
    df1 = df1.drop(columns=["_miss"])

    # attaching strictly past maintenance and failure history via merge_asof
    df1 = df1.sort_values(["timestamp", "machine_id"]).reset_index(drop=True)
    pm = df2[df2["record_type"] == "Preventive maintenance"][["machine_id", "event_timestamp"]].sort_values("event_timestamp")
    m1 = pd.merge_asof(df1[["machine_id", "timestamp"]], pm, left_on="timestamp", right_on="event_timestamp", by="machine_id", direction="backward", allow_exact_matches=False)
    df1["days_since_last_pm"] = (df1["timestamp"] - m1["event_timestamp"]).dt.total_seconds() / 86400.0

    fl = fails[["machine_id", "failure_time"]].sort_values("failure_time")
    m2 = pd.merge_asof(df1[["machine_id", "timestamp"]], fl, left_on="timestamp", right_on="failure_time", by="machine_id", direction="backward", allow_exact_matches=False)
    df1["days_since_last_failure"] = (df1["timestamp"] - m2["failure_time"]).dt.total_seconds() / 86400.0

    return df1.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)


# building 3/7/14-day failure labels excluding recovery windows and tail
def make_labels(df1, fails):
    labels = df1[["machine_id", "timestamp"]].copy()
    end_time = df1["timestamp"].max()

    for h in [3, 7, 14]:
        labels[f"label_h{h}"] = 0
        labels[f"usable_h{h}"] = labels["timestamp"] <= (end_time - pd.Timedelta(days=h))

    for _, f in fails.iterrows():
        m_mask = labels["machine_id"] == f["machine_id"]
        ft = f["failure_time"]
        rec_mask = m_mask & labels["timestamp"].between(ft, ft + pd.Timedelta(days=7))
        for h in [3, 7, 14]:
            labels.loc[rec_mask, f"usable_h{h}"] = False
            pos_mask = m_mask & (labels["timestamp"] < ft) & (labels["timestamp"] >= ft - pd.Timedelta(days=h))
            labels.loc[pos_mask, f"label_h{h}"] = 1

    return labels


# running full data prep and writing parquet files
def run_dataprep():
    cfg = get_cfg()
    s_raw = pd.read_csv(get_path(cfg["data"]["raw_sensor"]), parse_dates=["timestamp"])
    m_raw = pd.read_csv(get_path(cfg["data"]["raw_maintenance"]), parse_dates=["event_timestamp"])

    df1, quarantine, assets = clean_sensors(s_raw)
    df2, fails, backlog = clean_maintenance(m_raw, parse_ts(cfg["data"]["data_end"]))
    df1 = add_baseline(df1, fails)
    df1 = add_features(df1, df2, fails)
    labels = make_labels(df1, fails)

    out_dir = get_path(cfg["data"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    assets.to_parquet(out_dir / "assets.parquet", index=False)
    quarantine.to_parquet(out_dir / "sensor_quarantine.parquet", index=False)
    df2.to_parquet(out_dir / "maintenance_clean.parquet", index=False)
    fails.to_parquet(out_dir / "failure_events.parquet", index=False)
    backlog.to_parquet(out_dir / "open_backlog.parquet", index=False)
    df1.to_parquet(out_dir / "features.parquet", index=False)
    labels.to_parquet(out_dir / "labels.parquet", index=False)
    print("Saved processed parquet files to", out_dir)


if __name__ == "__main__":
    run_dataprep()
