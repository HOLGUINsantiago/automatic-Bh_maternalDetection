"""Bout post-processing: per-class smoothing + gap filling + minimum bout length, fitted on VAL.

Frame-level models fragment bouts (one real bout -> several short predicted ones), which distorts
bout counts and mean bout durations even when % time is right. Per class k, on the row grid of the
caches (one row = --stride frames):
    1. moving average of the probability over `smooth` rows
    2. threshold (val thresholds file)
    3. fill gaps (0-runs between two 1-runs) shorter than `min_gap` rows
    4. drop bouts shorter than `min_len` rows
(smooth, min_gap, min_len) is chosen on the VAL videos to minimise the relative error of the three
measures of the biological analysis (% time, bouts/min, mean bout duration) against the human labels,
keeping pooled frame F1 within --max-f1-drop of the raw prediction. Test/held-out are never used.

    python -m behavior_trainer.postprocess fit SEQ_vjepa2l_ft_e4 --thresholds-file results/vjepa_ft_thresholds.json \
        --out results/postprocess_vjepa2l_ft_e4.json
Then: condition_bias --postprocess <json>, predict --postprocess <json>.

Exclusive groups (--exclusive Selfgrooming,Groomingpups): classes that never co-occur in the labels and that
the model confuses with each other (same movement; the difference is whether the mouth is on the mother or
on the pups). Per-class decoding then splits one real grooming bout into alternating self/pup pieces and,
because pup grooming is almost only annotated in LBN cages, turns LBN self-grooming into pup grooming
(LBN/CONT bias). The group decoder detects bouts of "any member" on max(P_members) (cleaned as above with
its own threshold) and gives each whole bout the single member with the highest mean probability.
"""

import argparse
import glob
import itertools
import json
import os
from typing import Dict

import numpy as np

from .predict import PKG_ROOT, bouts, sigmoid

SMOOTH = [1, 3, 5, 9, 15, 23, 31]         # rows (x stride frames; 1 row = 4 frames = 0.13 s at 30 fps)
MIN_GAP = [0, 2, 4, 8, 15, 23, 30, 45]
MIN_LEN = [0, 2, 4, 8, 15, 23, 30]


def _runs(b: np.ndarray):
    """(starts, ends) of runs of 1s, end exclusive."""
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def clean(p: np.ndarray, thr: float, smooth: int = 1, min_gap: int = 0, min_len: int = 0) -> np.ndarray:
    """p: (T,) probabilities of one class -> cleaned binary (T,) int8."""
    if smooth > 1:
        k = np.ones(smooth) / smooth
        pad = smooth // 2
        p = np.convolve(np.pad(p, (pad, smooth - 1 - pad), mode="edge"), k, mode="valid")
    b = (p >= thr).astype(np.int8)
    if min_gap > 0:
        s, e = _runs(b)
        for i in range(len(s) - 1):                 # interior gaps only
            if s[i + 1] - e[i] < min_gap:
                b[e[i]:s[i + 1]] = 1
    if min_len > 0:
        s, e = _runs(b)
        for a, z in zip(s, e):
            if z - a < min_len:
                b[a:z] = 0
    return b


def apply(P: np.ndarray, thr: np.ndarray, params: Dict[int, dict]) -> np.ndarray:
    """P (T, K) probabilities -> (T, K) binary, post-processed where params has the class index."""
    out = (P >= thr.reshape(1, -1)).astype(np.int8)
    for k, q in params.items():
        if k != "groups":
            out[:, k] = clean(P[:, k], float(thr[k]), q["smooth"], q["min_gap"], q["min_len"])
    for idx, q in params.get("groups", []):
        apply_group(P, out, idx, q)
    return out


def apply_group(P: np.ndarray, out: np.ndarray, idx, q: dict) -> np.ndarray:
    """Exclusive group decoding in place on `out`: bouts of max(P[:, idx]) -> one member per bout."""
    idx = list(idx)
    anyb = clean(P[:, idx].max(1), float(q["thr"]), q["smooth"], q["min_gap"], q["min_len"])
    out[:, idx] = 0
    s, e = _runs(anyb)
    for a, z in zip(s, e):
        out[a:z, idx[int(np.argmax(P[a:z][:, idx].mean(0)))]] = 1
    return out


def load_params(path: str, class_names) -> Dict:
    """{class_idx: {smooth, min_gap, min_len}, ..., "groups": [(member idxs, {thr, smooth, min_gap, min_len})]}"""
    info = json.load(open(path, encoding="utf-8"))
    out = {class_names.index(c): q for c, q in info["classes"].items() if c in class_names}
    groups = [([class_names.index(c) for c in g["classes"]], g) for g in info.get("exclusive_groups", [])
              if all(c in class_names for c in g["classes"])]
    if groups:
        out["groups"] = groups
    return out


def _measures(b: np.ndarray, step_s: float):
    lens = bouts(b)
    dur_min = len(b) * step_s / 60.0
    return (100.0 * b.mean(), len(lens) / dur_min if dur_min else 0.0,
            float(lens.mean()) * step_s if len(lens) else np.nan)


def _objective(T, Pm):
    """T, Pm: (V, 3) true / predicted measures of the val videos -> mean relative abs error."""
    err = 0.0
    for j in range(3):
        t, p = T[:, j], Pm[:, j]
        m = ~(np.isnan(t) | np.isnan(p))
        if j == 2:                                  # bout duration: also penalise missing bouts
            miss = np.isnan(p) & ~np.isnan(t)
            err += miss.mean()
        if m.any():
            err += np.abs(p[m] - t[m]).mean() / max(np.abs(t[m]).mean(), 1e-6)
    return err


def fit(a):
    thr_info = json.load(open(os.path.join(PKG_ROOT, a.thresholds_file), encoding="utf-8"))
    class_names, thr = thr_info["class_names"], np.asarray(thr_info["val_thresholds"])
    step_s = a.stride / a.fps
    V = []
    for f in sorted(glob.glob(os.path.join(PKG_ROOT, "results", "features", a.feat, "*.npz"))):
        if os.path.basename(f).startswith("_"):
            continue
        d = np.load(f, allow_pickle=True)
        if str(d["split"]) == "val":
            V.append((sigmoid(d["logits"].astype(np.float32)), (d["labels"] > 0).astype(np.int8)))
    print(f"[post] {a.feat}: {len(V)} val videos")

    out = {}
    for k, c in enumerate(class_names):
        if c == "background":
            continue
        T = np.array([_measures(Y[:, k], step_s) for _, Y in V])
        n_true_bouts = sum(len(bouts(Y[:, k])) for _, Y in V)
        if n_true_bouts < a.min_bouts:
            print(f"   {c:14s} only {n_true_bouts} val bouts -> no post-processing")
            continue
        Yk = np.concatenate([Y[:, k] for _, Y in V])

        def score(sm, g, ml):
            B = [clean(P[:, k], thr[k], sm, g, ml) for P, _ in V]
            Pm = np.array([_measures(b, step_s) for b in B])
            bb = np.concatenate(B)
            tp = int((bb & Yk).sum()); fp = int((bb & (1 - Yk)).sum()); fn = int(((1 - bb) & Yk).sum())
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            return _objective(T, Pm), f1

        j0, f0 = score(1, 0, 0)
        best = (j0, f0, 1, 0, 0)
        for sm, g, ml in itertools.product(SMOOTH, [x for x in MIN_GAP if x <= a.max_gap], MIN_LEN):
            j, f1 = score(sm, g, ml)
            if f1 >= f0 - a.max_f1_drop and j < best[0]:
                best = (j, f1, sm, g, ml)
        j, f1, sm, g, ml = best
        out[c] = {"smooth": sm, "min_gap": g, "min_len": ml, "val_error_raw": round(j0, 4),
                  "val_error_post": round(j, 4), "val_f1_raw": round(f0, 4), "val_f1_post": round(f1, 4)}
        print(f"   {c:14s} smooth={sm:2d} gap={g:2d} min_len={ml:2d}  val error {j0:.3f} -> {j:.3f}  "
              f"F1 {f0:.3f} -> {f1:.3f}")
    groups = []
    for spec in a.exclusive:
        names = [c.strip() for c in spec.split(",")]
        idx = [class_names.index(c) for c in names]
        co = sum(int((Y[:, idx].sum(1) > 1).sum()) for _, Y in V)
        T = [np.array([_measures(Y[:, k], step_s) for _, Y in V]) for k in idx]
        Yg = [np.concatenate([Y[:, k] for _, Y in V]) for k in idx]
        per_class = {class_names.index(c): q for c, q in out.items()}

        def gscore(B):                             # B: list of (T, K) decoded val videos
            j, f = 0.0, []
            for m, k in enumerate(idx):
                j += _objective(T[m], np.array([_measures(b[:, k], step_s) for b in B]))
                bb = np.concatenate([b[:, k] for b in B])
                tp = int((bb & Yg[m]).sum()); fp = int((bb & (1 - Yg[m])).sum()); fn = int(((1 - bb) & Yg[m]).sum())
                f.append(2 * tp / max(2 * tp + fp + fn, 1))
            return j, float(np.mean(f))

        base = [apply(P, thr, per_class) for P, _ in V]
        j0, f0 = gscore(base)
        best = (j0, f0, None)
        for t, sm, g, ml in itertools.product([0.3, 0.4, 0.5, 0.6, 0.7], SMOOTH, [x for x in MIN_GAP if x <= a.max_gap], MIN_LEN):
            q = {"thr": t, "smooth": sm, "min_gap": g, "min_len": ml}
            j, f1 = gscore([apply_group(P, b.copy(), idx, q) for (P, _), b in zip(V, base)])
            if f1 >= f0 - a.max_f1_drop and j < best[0]:
                best = (j, f1, q)
        j, f1, q = best
        print(f"   group {names} (val co-occurrence {co} rows): error {j0:.3f} -> {j:.3f}  mean F1 {f0:.3f} -> {f1:.3f}"
              f"  {q if q else '(not better: off)'}")
        if q:
            groups.append({"classes": names, **q, "val_error_raw": round(j0, 4), "val_error_post": round(j, 4),
                           "val_f1_raw": round(f0, 4), "val_f1_post": round(f1, 4)})
    info = {"source_feat": a.feat, "thresholds_file": a.thresholds_file, "stride": a.stride, "fps": a.fps,
            "units": "rows of the cache grid (1 row = stride frames)", "classes": out, "exclusive_groups": groups}
    with open(os.path.join(PKG_ROOT, a.out), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"[post] -> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["fit"])
    ap.add_argument("feat", help="SEQ prediction cache with val videos")
    ap.add_argument("--thresholds-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--min-bouts", type=int, default=20, help="min true val bouts to fit a class")
    ap.add_argument("--max-f1-drop", type=float, default=0.02)
    ap.add_argument("--max-gap", type=int, default=8,
                    help="largest gap (rows) the fit may fill; larger gaps over-merge on new cohorts (C4 held-out)")
    ap.add_argument("--exclusive", nargs="*", default=["Selfgrooming,Groomingpups"],
                    help="comma-separated groups of mutually exclusive, confusable classes (decoded per bout)")
    a = ap.parse_args()
    fit(a)


if __name__ == "__main__":
    main()
