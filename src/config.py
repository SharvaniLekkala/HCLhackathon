# loading config settings and resolving project paths
import os
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


# reading settings.yaml once into a dict
def get_cfg():
    text = (ROOT / "config" / "settings.yaml").read_text(encoding="utf-8")
    return yaml.safe_load(text)


# converting a relative path into an absolute repo path
def get_path(rel_path):
    return ROOT / rel_path


# normalizing timestamps to the factory's local replay clock (IST)
def parse_ts(val):
    t = pd.Timestamp(val)
    if pd.isna(t):
        raise ValueError("A valid replay timestamp is required.")
    if t.tzinfo is not None:
        t = t.tz_convert("Asia/Kolkata").tz_localize(None)
    return t


# checking if safe mode kill switch is active
def is_safe_mode():
    return os.getenv("SAFE_MODE", "0") == "1"
