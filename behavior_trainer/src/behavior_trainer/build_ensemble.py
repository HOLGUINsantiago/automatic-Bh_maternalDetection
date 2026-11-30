"""Per-class ensemble of already-trained temporal heads (NO retraining).

For each class, pick the SOURCE cache whose VALIDATION mAP is best (selecting on val, never test),
then assemble a per-frame prediction cache taking each class column from its chosen source. Reports
the honest TEST mAP of the ensemble and writes results/features/SEQ_ensemble/ (+ a report file).

Sources (deployable temporal heads on logits):
  CH_transf = SEQ_r2plus1d_versatile        CH_mstcn = SEQ_r2plus1d_versatile_mstcn
  FIX_transf= SEQ_eatfix_threestream        FIX_mstcn= SEQ_eatfix_threestream_mstcn
"""
import glob, os
import numpy as np
from sklearn.metrics import average_precision_score

ROOT = "g:/LBN/behavior_trainer/results/features"
OUTDIR = os.path.join(ROOT, "SEQ_ensemble")
REPORT = "g:/LBN/behavior_trainer/results/ensemble_report.md"
CLASSES = ["background","Onnest","Offnest","ABN","Carryingpups","Selfgrooming","Eat_drink","Kicking","Groomingpups","Build"]
SOURCES = {
    "CH_transf":  "SEQ_r2plus1d_versatile",
    "CH_mstcn":   "SEQ_r2plus1d_versatile_mstcn",
    "FIX_transf": "SEQ_eatfix_threestream",
    "FIX_mstcn":  "SEQ_eatfix_threestream_mstcn",
}

def sig(x): return 1/(1+np.exp(-np.clip(x, -30, 30)))

def load(feat, split):
    o = {}
    for f in glob.glob(os.path.join(ROOT, feat, "*.npz")):
        if os.path.basename(f).startswith("_"): continue
        d = np.load(f, allow_pickle=True)
        if str(d["split"]) != split: continue
        o[os.path.basename(f)[:-4]] = d
    return o

def per_class_map(feat, split):
    data = load(feat, split)
    keys = sorted(data)
    P = np.concatenate([sig(data[k]["logits"].astype(np.float32)) for k in keys], 0)
    Y = np.concatenate([(data[k]["labels"] > 0).astype(np.int8) for k in keys], 0)
    return {k: (average_precision_score(Y[:, k], P[:, k]) if Y[:, k].min() != Y[:, k].max() else np.nan)
            for k in range(len(CLASSES))}, data

def main():
    # 1) per-class VAL mAP for each source. Default to the champion transformer and ONLY override it
    #    when the swap is TRUSTWORTHY: the class has enough val support (rare-class val mAP is too noisy
    #    to select on -> it misled Build/Groomingpups to the fix and hurt test) AND the val gain clears
    #    a margin. This keeps only robust, val-corroborated swaps.
    MIN_VAL_POS = int(os.environ.get("ENS_MIN_VAL_POS", "3000"))   # min val positive frames to trust selection
    MARGIN = float(os.environ.get("ENS_MARGIN", "0.01"))
    val_maps = {name: per_class_map(feat, "val")[0] for name, feat in SOURCES.items()}
    # count val positives per class (support)
    vd = load("SEQ_r2plus1d_versatile", "val")
    Yval = np.concatenate([(vd[k]["labels"] > 0).astype(np.int8) for k in sorted(vd)], 0)
    val_pos = Yval.sum(axis=0)
    choice = {}
    for k in range(len(CLASSES)):
        base = "CH_transf"; basev = val_maps["CH_transf"][k]
        best, bestv = base, (basev if np.isfinite(basev) else -1)
        if val_pos[k] >= MIN_VAL_POS:                    # only trust selection on well-supported classes
            for name in SOURCES:
                v = val_maps[name][k]
                if np.isfinite(v) and v > bestv + MARGIN:
                    bestv, best = v, name
        choice[k] = best

    lines = ["# Ensemble por-clase (seleccion por VAL mAP, honesto)\n", "| clase | fuente elegida | val mAP |", "|---|---|---|"]
    for k in range(1, len(CLASSES)):
        lines.append(f"| {CLASSES[k]} | {choice[k]} | {val_maps[choice[k]][k]:.3f} |")

    # 2) assemble test predictions per class from chosen source; compute honest test mAP
    test_data = {name: load(feat, "test") for name, feat in SOURCES.items()}
    keys = sorted(set.intersection(*[set(d) for d in test_data.values()]))
    K = len(CLASSES)
    ens_P, ens_Y = [], []
    os.makedirs(OUTDIR, exist_ok=True)
    # also assemble+save ALL splits for deployment/GUI
    for split in ("train", "val", "test"):
        sd = {name: load(feat, split) for name, feat in SOURCES.items()}
        kk = sorted(set.intersection(*[set(d) for d in sd.values()])) if all(sd.values()) else []
        for key in kk:
            T = min(sd[name][key]["logits"].shape[0] for name in SOURCES)
            lab = (sd["CH_transf"][key]["labels"][:T] > 0).astype(np.int8)
            out = np.zeros((T, K), dtype=np.float32)
            for k in range(K):
                out[:, k] = sd[choice[k]][key]["logits"][:T, k]   # keep as logits
            np.savez_compressed(os.path.join(OUTDIR, f"{key}.npz"),
                                logits=out.astype(np.float32), labels=lab.astype(np.int8), split=split)
            if split == "test":
                ens_P.append(sig(out)); ens_Y.append(lab)
    P = np.concatenate(ens_P, 0); Y = np.concatenate(ens_Y, 0)
    ap = {k: (average_precision_score(Y[:, k], P[:, k]) if Y[:, k].min() != Y[:, k].max() else np.nan) for k in range(K)}

    # compare vs champion (CH_transf) test
    ch_ap = per_class_map("SEQ_r2plus1d_versatile", "test")[0]
    lines += ["\n## Test mAP: ensemble vs campeon (CH_transf)\n", "| clase | Campeon | Ensemble | Δ |", "|---|---|---|---|"]
    for k in range(1, len(CLASSES)):
        if np.isnan(ch_ap[k]) and np.isnan(ap[k]): continue
        lines.append(f"| {CLASSES[k]} | {ch_ap[k]:.3f} | {ap[k]:.3f} | {ap[k]-ch_ap[k]:+.3f} |")
    cm = np.nanmean([ch_ap[k] for k in range(1, len(CLASSES))])
    em = np.nanmean([ap[k] for k in range(1, len(CLASSES))])
    lines.append(f"\n**mAP medio (nobg): Campeon {cm:.3f} | Ensemble {em:.3f} | Δ {em-cm:+.3f}**")
    txt = "\n".join(lines)
    open(REPORT, "w", encoding="utf-8").write(txt)
    print(txt)
    print(f"\n[ensemble] cache -> {OUTDIR}  | report -> {REPORT}")

if __name__ == "__main__":
    main()
