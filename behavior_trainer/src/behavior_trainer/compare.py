"""Leaderboard over registered runs (honest per-class mAP). Usage: python -m behavior_trainer.compare"""

import json
import sqlite3
import sys

from .registry_results import _DB


def main(db_path: str = _DB, focus=("Selfgrooming", "Build", "Kicking", "Carryingpups")):
    try:
        c = sqlite3.connect(db_path)
        rows = c.execute("SELECT run_id, backbone, map_mean_nobg, f1_valthresh_mean_nobg, per_class_map "
                         "FROM runs ORDER BY map_mean_nobg DESC").fetchall()
    except sqlite3.OperationalError:
        print("No runs registered yet."); return
    if not rows:
        print("No runs registered yet."); return

    hdr = f"{'run_id':40s} {'backbone':16s} {'mAP':>6s} {'F1@val':>7s} " + " ".join(f"{f[:9]:>9s}" for f in focus)
    print(hdr); print("-" * len(hdr))
    for run_id, backbone, mapm, f1m, pcm in rows:
        pcm = json.loads(pcm) if pcm else {}
        foc = " ".join(f"{pcm.get(f, float('nan')):9.3f}" for f in focus)
        print(f"{run_id:40s} {str(backbone):16s} {mapm:6.3f} {f1m:7.3f} {foc}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else _DB)
