"""History / library: past analyses stored as JSON records in the user's
data dir, reopenable from the History tab."""
from __future__ import annotations

import json
import os
import time


def data_dir() -> str:
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    d = os.path.join(base, "biometric-analysis-suite")
    os.makedirs(os.path.join(d, "reports"), exist_ok=True)
    os.makedirs(os.path.join(d, "downloads"), exist_ok=True)
    os.makedirs(os.path.join(d, "cache"), exist_ok=True)
    return d


def _index_path():
    return os.path.join(data_dir(), "history.json")


def load_history() -> list[dict]:
    try:
        with open(_index_path()) as f:
            return json.load(f)
    except Exception:
        return []


def add_record(record: dict) -> dict:
    rec = dict(record)
    rec.setdefault("id", str(int(time.time() * 1000)))
    rec.setdefault("created", time.strftime("%Y-%m-%d %H:%M"))
    hist = load_history()
    # Reopening/re-saving the same result must not duplicate the entry
    # (audit #13): an existing record for the same result file is
    # refreshed in place instead of inserted again.
    if rec.get("json_path"):
        hist = [h for h in hist if h.get("json_path") != rec["json_path"]]
    hist.insert(0, rec)
    with open(_index_path(), "w") as f:
        json.dump(hist, f, indent=1)
    return rec


def load_result(record: dict) -> dict | None:
    p = record.get("json_path")
    if p and os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None
