"""Autonomous final verdict: fix TEMPORAL head vs champion TEMPORAL head, written to a file so it
can be read locally (no wifi / no agent needed).

Compares, on the TEST split, the two deployable temporal heads (transformer on logits):
  - champion : SEQ_r2plus1d_versatile        (test mAP ~0.707)
  - fix      : SEQ_eatfix_threestream        (three-stream + flow + hardneg -> temporal)

Writes results/eatfix_vs_champion_verdict.md with per-class mAP + Eat_drink bouts/FP + means.
"""
import glob, os, sys
import numpy as np
from sklearn.metrics import average_precision_score

ROOT = "g:/LBN/behavior_trainer/results/features"
OUT = "g:/LBN/behavior_trainer/results/eatfix_vs_champion_verdict.md"
CLASSES = ["background","Onnest","Offnest","ABN","Carryingpups","Selfgrooming","Eat_drink","Kicking","Groomingpups","Build"]
EAT = 6
def sig(x): return 1/(1+np.exp(-np.clip(x,-30,30)))
def bouts(b):
    d = np.diff(np.concatenate([[0], b, [0]])); return int((d == 1).sum())

def load(feat):
    out = {}
    for f in glob.glob(os.path.join(ROOT, feat, "*.npz")):
        if os.path.basename(f).startswith("_"): continue
        d = np.load(f, allow_pickle=True)
        if str(d["split"]) != "test": continue
        out[os.path.basename(f)[:-4]] = (sig(d["logits"].astype(np.float32)), (d["labels"] > 0).astype(np.int8))
    return out

def main():
    champ_feat = "SEQ_r2plus1d_versatile"
    fix_feat = "SEQ_eatfix_threestream"
    champ, fix = load(champ_feat), load(fix_feat)
    keys = sorted(set(champ) & set(fix))
    lines = []
    def w(s=""): lines.append(s)
    if not keys:
        w(f"# Veredicto no disponible")
        w(f"No hay test en comun entre {champ_feat} ({len(champ)}) y {fix_feat} ({len(fix)}).")
        open(OUT, "w", encoding="utf-8").write("\n".join(lines)); print("\n".join(lines)); return

    def per_class(cache):
        P = np.concatenate([cache[k][0] for k in keys], 0)
        Y = np.concatenate([cache[k][1] for k in keys], 0)
        ap = {}
        for k in range(1, len(CLASSES)):
            ap[k] = average_precision_score(Y[:, k], P[:, k]) if Y[:, k].min() != Y[:, k].max() else float('nan')
        return ap
    ac, af = per_class(champ), per_class(fix)

    w(f"# Veredicto FINAL: cabeza temporal FIX vs CAMPEON (test, {len(keys)} videos)")
    w(f"champion = {champ_feat} | fix = {fix_feat}\n")
    w("| clase | Campeon mAP | Fix mAP | Δ |")
    w("|---|---|---|---|")
    deltas = []
    for k in range(1, len(CLASSES)):
        if np.isnan(ac[k]) and np.isnan(af[k]): continue
        dv = af[k] - ac[k]
        deltas.append((CLASSES[k], ac[k], af[k], dv))
        w(f"| {CLASSES[k]} | {ac[k]:.3f} | {af[k]:.3f} | {dv:+.3f} |")
    cm = np.nanmean([ac[k] for k in range(1, len(CLASSES))])
    fm = np.nanmean([af[k] for k in range(1, len(CLASSES))])
    w(f"\n**mAP medio (nobg): Campeon {cm:.3f} | Fix {fm:.3f} | Δ {fm-cm:+.3f}**\n")

    # Eat_drink bouts / FP
    def eat_bouts(cache):
        pb = gb = fp = 0
        for k in keys:
            p, y = cache[k]; pred = p[:, EAT] >= 0.5
            pb += bouts(pred.astype(int)); gb += bouts(y[:, EAT]); fp += int((pred & (y[:, EAT] == 0)).sum())
        return pb, gb, fp
    pbc, gbc, fpc = eat_bouts(champ); pbf, gbf, fpf = eat_bouts(fix)
    w("## Eat_drink (bouts / falsos positivos)")
    w("| | Campeon | Fix |")
    w("|---|---|---|")
    w(f"| bouts predichos (GT={gbc}) | {pbc} | {pbf} |")
    w(f"| FP frames | {fpc} | {fpf} |")

    # verdict summary
    regress = [c for c,_,_,d in deltas if d < -0.02]
    improve = [c for c,_,_,d in deltas if d > 0.02]
    w("\n## Resumen")
    w(f"- Mejoras (>+0.02): {', '.join(improve) if improve else 'ninguna'}")
    w(f"- Regresiones (<-0.02): {', '.join(regress) if regress else 'ninguna'}")
    better_avg = fm > cm
    w(f"- mAP medio: **{'FIX mejor' if better_avg else 'CAMPEON mejor'}** ({fm:.3f} vs {cm:.3f})")
    w(f"- Regla estricta (mejor/igual en todo): {'CUMPLE -> usar FIX' if not regress else 'NO cumple (regresa '+','.join(regress)+') -> tu decides'}")
    txt = "\n".join(lines)
    open(OUT, "w", encoding="utf-8").write(txt)
    print(txt)
    print(f"\n[final_compare] escrito -> {OUT}")

if __name__ == "__main__":
    main()
