"""Lightweight results registry: one SQLite row per run for reproducible leaderboards.

Records config (backbone/recipe/augmentation), honest per-class mAP + summary metrics, the
best-checkpoint path and run dir. ``compare.py`` reads this to rank architectures/hparams.
"""

import hashlib
import json
import os
import sqlite3
import time
from typing import Optional

from omegaconf import OmegaConf

_DB = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "results", "runs.sqlite")


def _conn(db_path: str = _DB):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    c = sqlite3.connect(db_path)
    c.execute("""CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY, ts REAL, backbone TEXT, config_hash TEXT,
        map_mean_nobg REAL, f1_valthresh_mean_nobg REAL,
        per_class_map TEXT, summary TEXT, config TEXT, checkpoint TEXT, run_dir TEXT)""")
    return c


def log_run(cfg, report, checkpoint_path: Optional[str], run_dir: str, db_path: str = _DB):
    cfg_yaml = OmegaConf.to_yaml(cfg)
    config_hash = hashlib.md5(cfg_yaml.encode()).hexdigest()[:12]
    summary = report.summary()
    per_class_map = {n: float(m) for n, m in zip(report.class_names, report.mAP)}
    model_name = cfg.get("run_name", None)
    if not model_name:
        m = cfg.get("model", None)
        model_name = (m.get("name", m.get("backbone", "?")) if m else "?")
    run_id = f"{time.strftime('%y%m%d_%H%M%S')}_{model_name}_{config_hash}"
    with _conn(db_path) as c:
        c.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
            run_id, time.time(), str(model_name), config_hash,
            summary.get("mAP_class_mean_nobg", 0.0), summary.get("f1_valthresh_class_mean_nobg", 0.0),
            json.dumps(per_class_map), json.dumps(summary), cfg_yaml, checkpoint_path or "", run_dir))
        c.commit()
    print(f"[registry] logged run {run_id} (mAP={summary.get('mAP_class_mean_nobg', 0):.3f})")
    return run_id
