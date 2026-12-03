"""Combine two models' caches (same videos, same row grid).

LATE fusion of two prediction caches (SEQ_*): p = w_k * p_A + (1 - w_k) * p_B per class k, with w_k
chosen on the VAL split only (pooled val frames, grid 0, 0.1, ..., 1; classes with too few val
positives get 0.5). Writes a new prediction cache (logit of the fused probability), usable by
compare_caches / condition_bias / the webapp:
    python -m behavior_trainer.fusion late SEQ_r2plus1d_versatile SEQ_vjepa2l_ft --out FUSE_champ_vjft \
        --heldout SEQ_heldout_champion SEQ_vjepa2l_ft_heldout

CONCAT of two feature caches (inputs of temporal heads) -> one cache [A | B] for a joint temporal head:
    python -m behavior_trainer.fusion concat r2plus1d_versatile vjepa2l_ft --out CAT_champ_vjft \
        --heldout heldout_champion vjepa2l_ft_heldout
    python -m behavior_trainer.train_temporal --config-name config_temporal feat_name=CAT_champ_vjft \
        +modality_split=<dim of A, printed> +modality_drop=0.3
"""

import argparse
import glob
import json
import os

import numpy as np

from .metrics import per_class_map_auroc
from .predict import PKG_ROOT, sigmoid

FEAT = os.path.join(PKG_ROOT, "results", "features")


def pair_files(a: str, b: str):
    fa = {os.path.basename(f) for f in glob.glob(os.path.join(FEAT, a, "*.npz")) if not os.path.basename(f).startswith("_")}
    fb = {os.path.basename(f) for f in glob.glob(os.path.join(FEAT, b, "*.npz")) if not os.path.basename(f).startswith("_")}
    common = sorted(fa & fb)
    if len(common) < max(len(fa), len(fb)):
        print(f"[fusion] {a}: {len(fa)}, {b}: {len(fb)} -> {len(common)} common videos")
    if not common:
        raise SystemExit(f"[fusion] no common videos between {a} and {b}")
    return common


def load_pair(a, b, name):
    da, db = np.load(os.path.join(FEAT, a, name), allow_pickle=True), np.load(os.path.join(FEAT, b, name), allow_pickle=True)
    if da["logits"].shape[0] != db["logits"].shape[0] or not np.array_equal(da["labels"] > 0, db["labels"] > 0):
        raise SystemExit(f"[fusion] {name}: rows/labels differ between {a} and {b}")
    return da, db


def write(out, name, logits, labels, split):
    os.makedirs(os.path.join(FEAT, out), exist_ok=True)
    np.savez_compressed(os.path.join(FEAT, out, name), logits=logits, labels=labels, split=split)


def late(a):
    names = pair_files(a.A, a.B)
    PA, PB, Y = [], [], []
    for n in names:
        da, db = load_pair(a.A, a.B, n)
        if str(da["split"]) == "val":
            PA.append(sigmoid(da["logits"].astype(np.float32))); PB.append(sigmoid(db["logits"].astype(np.float32)))
            Y.append((da["labels"] > 0).astype(np.int8))
    PA, PB, Y = np.concatenate(PA), np.concatenate(PB), np.concatenate(Y)
    K, grid = Y.shape[1], np.round(np.linspace(0, 1, 11), 2)
    w = np.full(K, 0.5)
    table = []
    for k in range(K):
        if Y[:, k].sum() < a.min_pos:
            table.append((k, int(Y[:, k].sum()), None)); continue
        aps = [per_class_map_auroc((g * PA[:, [k]] + (1 - g) * PB[:, [k]]), Y[:, [k]])["mAP"][0] for g in grid]
        w[k] = grid[int(np.nanargmax(aps))]
        table.append((k, int(Y[:, k].sum()), (aps[-1], aps[0], max(aps))))
    class_names = json.load(open(os.path.join(PKG_ROOT, "results", "champion_thresholds.json")))["class_names"]
    print(f"[fusion] val weights w (1 = only {a.A}, 0 = only {a.B}):")
    for k, npos, ap in table:
        extra = f"val AP A={ap[0]:.3f} B={ap[1]:.3f} fused={ap[2]:.3f}" if ap else f"only {npos} val positives -> 0.5"
        print(f"   {class_names[k]:14s} w={w[k]:.1f}  {extra}")

    def fuse(A, B, out):
        for n in pair_files(A, B):
            da, db = load_pair(A, B, n)
            p = w * sigmoid(da["logits"].astype(np.float32)) + (1 - w) * sigmoid(db["logits"].astype(np.float32))
            p = np.clip(p, 1e-6, 1 - 1e-6)
            write(out, n, np.log(p / (1 - p)).astype(np.float32), da["labels"], str(da["split"]))
    fuse(a.A, a.B, a.out)
    if a.heldout:
        fuse(a.heldout[0], a.heldout[1], f"{a.out}_heldout")
    json.dump({"A": a.A, "B": a.B, "weights_A": w.tolist(), "class_names": class_names},
              open(os.path.join(FEAT, a.out, "_weights.json"), "w"), indent=1)
    print(f"[fusion] -> {a.out}" + (f", {a.out}_heldout" if a.heldout else ""))


def concat(a):
    def run(A, B, out):
        dim = None
        for n in pair_files(A, B):
            da, db = load_pair(A, B, n)
            xa, xb = da["logits"].astype(np.float16), db["logits"].astype(np.float16)
            dim = xa.shape[1]
            write(out, n, np.concatenate([xa, xb], 1), da["labels"], str(da["split"]))
        return dim
    dim = run(a.A, a.B, a.out)
    if a.heldout:
        run(a.heldout[0], a.heldout[1], f"{a.out}_heldout")
    print(f"[fusion] -> {a.out}: [{a.A} ({dim}) | {a.B}]  -> use +modality_split={dim}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["late", "concat"])
    ap.add_argument("A"); ap.add_argument("B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--heldout", nargs=2, metavar=("A_HELDOUT", "B_HELDOUT"))
    ap.add_argument("--min-pos", type=int, default=50, help="late: min val positive frames to fit a class weight")
    a = ap.parse_args()
    (late if a.mode == "late" else concat)(a)


if __name__ == "__main__":
    main()
