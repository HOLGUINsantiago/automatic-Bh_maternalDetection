"""Honest metric reporting for DeepEthogram feature-extractor / sequence runs.

Problem this addresses
----------------------
DeepEthogram reports ``f1_by_class`` / ``f1_class_mean_nobg`` at the *oracle*
threshold: for every class it picks the probability threshold that MAXIMISES F1
on the very same set being scored (see
``deepethogram/metrics.py::evaluate_thresholds`` -> ``optimum_indices``). That is
the best F1 achievable with thresholds fitted to the test labels, so it
systematically overstates what you get at inference time, where a single fixed
set of thresholds is applied to a brand-new (out-of-distribution) video.

Everything needed to compute *honest* numbers is already stored in
``classification_metrics.h5`` under ``<split>/metrics_by_threshold`` (200-point
precision / recall / F1 curves per class). This script re-reads those curves and
reports F1 / precision / recall under several threshold policies, plus the
threshold-free metrics (mAP, AUROC), WITHOUT re-running inference or needing a GPU.

Policies compared per class
---------------------------
- ``oracle_test``  : threshold argmax-F1 on the test set itself (== what DEG prints).
- ``fixed_0.5``    : single 0.5 threshold for every class.
- ``val_threshold``: the per-class optimum thresholds fitted on the VALIDATION set
                     (best val epoch) then applied to test -- closest proxy to real
                     inference on same-distribution data.

Usage
-----
    python report_honest_metrics.py --run-dir models/phase_2_..._feature_extractor_train

By default it reads:
    <run-dir>/test_eval_split7_final/classification_metrics.h5   (test curves)
    <run-dir>/classification_metrics.h5                          (val thresholds)
Override with --test-h5 / --val-h5 as needed.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import h5py
import numpy as np
import pandas as pd

DEFAULT_CLASS_NAMES = [
    "background", "Onnest", "Offnest", "ABN", "Carryingpups",
    "Selfgrooming", "Eat_drink", "Kicking", "Groomingpups", "Build",
]


def _last(arr: np.ndarray) -> np.ndarray:
    """Return the last epoch slice of a (E, ...) metrics array."""
    arr = np.asarray(arr)
    return arr[-1]


def _load_threshold_curves(h5_path: Path) -> Dict[str, np.ndarray]:
    """Load per-threshold curves for the test split from a metrics h5.

    Returns a dict with thresholds (M,), f1/precision/recall (M, K),
    plus threshold-free mAP (K,) and auroc (K,).
    """
    with h5py.File(h5_path, "r") as f:
        if "test" not in f:
            raise KeyError(f"No 'test' group in {h5_path}")
        g = f["test"]
        mbt = g["metrics_by_threshold"]
        out = {
            "thresholds": _last(mbt["thresholds"]),          # (M,)
            "f1": _last(mbt["f1"]),                            # (M, K)
            "precision": _last(mbt["precision"]),             # (M, K)
            "recall": _last(mbt["recall"]),                   # (M, K)
            "mAP": _last(g["mAP_by_class"]),                  # (K,)
            "auroc": _last(g["auroc_by_class"]),              # (K,)
            "optimum_test": _last(mbt["optimum"]),            # (K,)
        }
    return out


def _load_val_thresholds(
    val_h5_path: Path, key_metric: str = "f1_class_mean_nobg"
) -> np.ndarray:
    """Return per-class optimum thresholds fitted on the val set at its best epoch."""
    with h5py.File(val_h5_path, "r") as f:
        if "val" not in f or "metrics_by_threshold" not in f["val"]:
            raise KeyError(f"No 'val/metrics_by_threshold' in {val_h5_path}")
        val = f["val"]
        scores = np.asarray(val[key_metric], dtype=float)
        best_epoch = int(np.nanargmax(scores))
        optimum = np.asarray(val["metrics_by_threshold"]["optimum"])[best_epoch]
    return optimum


def _nearest_index(thresholds: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(thresholds - target)))


def _metrics_at_thresholds(
    curves: Dict[str, np.ndarray], per_class_thresholds: np.ndarray
) -> Dict[str, np.ndarray]:
    """Pick f1/precision/recall from the curves at the given per-class thresholds."""
    T = curves["thresholds"]
    K = curves["f1"].shape[1]
    f1 = np.zeros(K)
    prec = np.zeros(K)
    rec = np.zeros(K)
    used = np.zeros(K)
    for k in range(K):
        idx = _nearest_index(T, float(per_class_thresholds[k]))
        f1[k] = curves["f1"][idx, k]
        prec[k] = curves["precision"][idx, k]
        rec[k] = curves["recall"][idx, k]
        used[k] = T[idx]
    return {"f1": f1, "precision": prec, "recall": rec, "threshold": used}


def build_report(
    test_h5: Path,
    val_h5: Optional[Path],
    class_names: List[str],
) -> Dict:
    curves = _load_threshold_curves(test_h5)
    K = curves["f1"].shape[1]
    if len(class_names) != K:
        class_names = [f"class_{i}" for i in range(K)]
    nonbg = slice(1, None) if K > 1 else slice(0, None)

    policies: Dict[str, np.ndarray] = {
        "oracle_test": curves["optimum_test"],
        "fixed_0.5": np.full(K, 0.5),
    }
    if val_h5 is not None and val_h5.is_file():
        try:
            policies["val_threshold"] = _load_val_thresholds(val_h5)
        except KeyError as exc:
            print(f"[!] Could not load val thresholds: {exc}")

    policy_results = {name: _metrics_at_thresholds(curves, thr) for name, thr in policies.items()}

    # Per-class table: threshold-free metrics + F1 under each policy.
    rows = []
    for k, cname in enumerate(class_names):
        row = {
            "class": cname,
            "mAP": float(curves["mAP"][k]),
            "auroc": float(curves["auroc"][k]),
        }
        for pname, res in policy_results.items():
            row[f"f1_{pname}"] = float(res["f1"][k])
            row[f"precision_{pname}"] = float(res["precision"][k])
            row[f"recall_{pname}"] = float(res["recall"][k])
            row[f"thr_{pname}"] = float(res["threshold"][k])
        rows.append(row)
    per_class = pd.DataFrame(rows)

    summary = {
        "test_h5": str(test_h5),
        "val_h5": str(val_h5) if val_h5 else None,
        "mAP_class_mean_nobg": float(np.mean(curves["mAP"][nonbg])),
        "auroc_class_mean_nobg": float(np.mean(curves["auroc"][nonbg])),
    }
    for pname, res in policy_results.items():
        summary[f"f1_class_mean_nobg_{pname}"] = float(np.mean(res["f1"][nonbg]))
        summary[f"precision_class_mean_nobg_{pname}"] = float(np.mean(res["precision"][nonbg]))
        summary[f"recall_class_mean_nobg_{pname}"] = float(np.mean(res["recall"][nonbg]))

    return {"summary": summary, "per_class": per_class, "policies": list(policy_results.keys())}


def _print_report(report: Dict) -> None:
    s = report["summary"]
    per_class = report["per_class"]
    policies = report["policies"]

    print("\n" + "=" * 78)
    print("HONEST METRIC REPORT (computed from stored per-threshold curves)")
    print("=" * 78)
    print(f"test_h5: {s['test_h5']}")
    print(f"val_h5 : {s['val_h5']}")

    print("\n-- Class-mean (no background) F1 by threshold policy --")
    for p in policies:
        print(
            f"   {p:16s}  F1={s[f'f1_class_mean_nobg_{p}']:.3f}"
            f"  P={s[f'precision_class_mean_nobg_{p}']:.3f}"
            f"  R={s[f'recall_class_mean_nobg_{p}']:.3f}"
        )
    print(f"   {'mAP (thr-free)':16s}  {s['mAP_class_mean_nobg']:.3f}")
    print(f"   {'AUROC (thr-free)':16s}  {s['auroc_class_mean_nobg']:.3f}")

    if "f1_class_mean_nobg_oracle_test" in s and "f1_class_mean_nobg_val_threshold" in s:
        gap = s["f1_class_mean_nobg_oracle_test"] - s["f1_class_mean_nobg_val_threshold"]
        print(f"\n   >>> Optimism gap (oracle_test - val_threshold): {gap:+.3f} F1 <<<")

    print("\n-- Per-class F1 --")
    cols = ["class", "mAP", "auroc"] + [f"f1_{p}" for p in policies]
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(per_class[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def write_outputs(report: Dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    per_class_csv = out_dir / "honest_metrics_per_class.csv"
    summary_json = out_dir / "honest_metrics_summary.json"
    report["per_class"].to_csv(per_class_csv, index=False)
    summary_json.write_text(json.dumps(report["summary"], indent=2), encoding="utf-8")
    print(f"\nSaved: {per_class_csv}")
    print(f"Saved: {summary_json}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Report honest (non-oracle) DEG metrics from stored threshold curves.")
    p.add_argument("--run-dir", default=None, help="Training run dir; used to locate default test/val h5.")
    p.add_argument("--test-h5", default=None, help="Metrics h5 containing test/metrics_by_threshold.")
    p.add_argument("--val-h5", default=None, help="Metrics h5 containing val/metrics_by_threshold (for val_threshold policy).")
    p.add_argument("--test-eval-subdir", default="test_eval_split7_final", help="Subdir of run-dir holding the test eval h5.")
    p.add_argument("--out-dir", default=None, help="Where to write CSV/JSON (default: alongside test h5).")
    p.add_argument("--class-names", default=None, help="Comma-separated class names (default: maternal 10-class order).")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.test_h5:
        test_h5 = Path(args.test_h5)
    elif args.run_dir:
        test_h5 = Path(args.run_dir) / args.test_eval_subdir / "classification_metrics.h5"
    else:
        raise SystemExit("Provide --test-h5 or --run-dir")

    if args.val_h5:
        val_h5: Optional[Path] = Path(args.val_h5)
    elif args.run_dir:
        val_h5 = Path(args.run_dir) / "classification_metrics.h5"
    else:
        val_h5 = None

    class_names = (
        [x.strip() for x in args.class_names.split(",") if x.strip()]
        if args.class_names else DEFAULT_CLASS_NAMES
    )

    if not test_h5.is_file():
        raise SystemExit(f"test h5 not found: {test_h5}")

    report = build_report(test_h5, val_h5, class_names)
    _print_report(report)

    out_dir = Path(args.out_dir) if args.out_dir else test_h5.parent
    write_outputs(report, out_dir)


if __name__ == "__main__":
    main()
