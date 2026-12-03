"""Per-class frame mAP of several prediction caches side by side (threshold-free).

    python -m behavior_trainer.compare_caches SEQ_r2plus1d_versatile:test SEQ_vjepa2l_256:test \
        SEQ_heldout_champion:all SEQ_vjepa2l_256_heldout:all --out results/compare_vjepa.md

Each set is FEAT:SPLIT (split = train|val|test|all) of results/features/<FEAT>/*.npz whose `logits`
are per-class logits (SEQ_* caches). Frames of all videos of a set are pooled.
"""

import argparse
import glob
import json
import os

import numpy as np

from .metrics import per_class_map_auroc
from .predict import PKG_ROOT, sigmoid


def load(feat: str, split: str):
    P, Y = [], []
    for f in sorted(glob.glob(os.path.join(PKG_ROOT, "results", "features", feat, "*.npz"))):
        if os.path.basename(f).startswith("_"):
            continue
        d = np.load(f, allow_pickle=True)
        if split != "all" and str(d["split"]) != split:
            continue
        P.append(sigmoid(d["logits"].astype(np.float32)))
        Y.append((d["labels"] > 0).astype(np.int8))
    if not P:
        raise SystemExit(f"[compare] no videos for {feat}:{split}")
    return np.concatenate(P), np.concatenate(Y), len(P)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--thresholds-file", default="results/champion_thresholds.json")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    names = json.load(open(os.path.join(PKG_ROOT, a.thresholds_file), encoding="utf-8"))["class_names"]

    res, info = {}, {}
    for s in a.sets:
        feat, split = s.split(":") if ":" in s else (s, "all")
        P, Y, n = load(feat, split)
        res[s] = per_class_map_auroc(P, Y)["mAP"]
        info[s] = f"{n} vídeos, {len(Y)} frames"

    lines = ["| clase | " + " | ".join(a.sets) + " |", "|---|" + "---|" * len(a.sets)]
    for i, c in enumerate(names):
        if c == "background":
            continue
        lines.append(f"| {c} | " + " | ".join(f"{res[s][i]:.3f}" if np.isfinite(res[s][i]) else "–" for s in a.sets) + " |")
    lines.append("| **media (sin background)** | " + " | ".join(f"**{np.nanmean(res[s][1:]):.3f}**" for s in a.sets) + " |")
    lines += ["", "; ".join(f"`{s}`: {info[s]}" for s in a.sets)]
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        out = a.out if os.path.isabs(a.out) else os.path.join(PKG_ROOT, a.out)
        with open(out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main()
