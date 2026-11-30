"""Honest test evaluation: probabilities -> per-class mAP/AUROC + P/R/F1 at val thresholds.

Reused both at the end of training and standalone on a saved checkpoint. Never uses
oracle-on-test thresholds.
"""

import json
import os
from typing import Optional

import numpy as np
import torch

from .metrics import build_honest_report, HonestReport


@torch.no_grad()
def collect_probs(lit, loader, device) -> tuple:
    lit.eval().to(device)
    ps, ys = [], []
    for x, y in loader:
        x = x.to(device)
        x = lit._aug_eval.to(device)(x, lit.num_images)
        logits = lit.model(x)
        ps.append(torch.sigmoid(logits).float().cpu().numpy())
        ys.append(y.int().numpy())
    return np.concatenate(ps, 0), np.concatenate(ys, 0)


def evaluate_and_report(trainer, lit, dm, out_dir: str,
                        checkpoint_path: Optional[str] = None) -> HonestReport:
    ckpt = checkpoint_path or getattr(trainer.checkpoint_callback, "best_model_path", None)
    if ckpt and os.path.isfile(ckpt):
        state = torch.load(ckpt, map_location="cpu")["state_dict"]
        lit.load_state_dict(state)
        print(f"[eval] loaded best checkpoint: {ckpt}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if dm.test_ds is None:
        dm.setup("test")
    probs, labels = collect_probs(lit, dm.test_dataloader(), device)
    report = build_honest_report(probs, labels, lit.class_names, val_thresholds=lit.val_thresholds)

    _write(report, out_dir)
    print("\n[eval] honest test summary:")
    for k, v in report.summary().items():
        print(f"   {k:36s} {v:.4f}")
    return report


def _write(report: HonestReport, out_dir: str):
    import csv
    os.makedirs(out_dir, exist_ok=True)
    rows = report.to_rows()
    if rows:
        with open(os.path.join(out_dir, "honest_metrics_per_class.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    with open(os.path.join(out_dir, "honest_metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(report.summary(), f, indent=2)
