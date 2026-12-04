"""Does the model distort the LBN vs CONT comparison?

The biological analysis compares behaviour measures (% time, number of bouts, mean bout duration)
between conditions. Good frame-level mAP does not guarantee that comparison is safe: if the model
errs DIFFERENTLY in LBN cages (less bedding, different nest look) than in CONT cages, it can create
or hide condition effects. This script measures that directly on annotated videos.

For each annotated video (a SEQ prediction cache: logits + labels) and each class:
    true measure (from the human labels)  vs  predicted measure (model, thresholded)
Then per class x measure:
    effect_true = mean_LBN(true) - mean_CONT(true)       <- what the annotation says
    effect_pred = mean_LBN(pred) - mean_CONT(pred)       <- what the model would report
    distortion  = effect_pred - effect_true              (bootstrap 95% CI, resampling videos)
A CI that excludes 0 means the model changes the LBN-CONT difference for that measure.

    python -m behavior_trainer.condition_bias                         # test split + held-out, val thresholds
    python -m behavior_trainer.condition_bias --sets SEQ_r2plus1d_versatile:test --thresholds auto

Writes results/condition_bias_report.md and results/condition_bias_per_video.csv.
Caveats: videos from the same cage are not independent (the CI is optimistic when few cages);
held-out has 2 CONT cages vs 3 LBN cages, so read it as a warning signal, not a test.
"""

import argparse
import glob
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd

from .postprocess import apply as apply_post, load_params
from .predict import PKG_ROOT, RELIABILITY, bouts, parse_name, pick_thresholds, sigmoid

MEASURES = {"pct_time": "% tiempo", "n_bouts_per_min": "bouts/min", "mean_bout_s": "duración media bout (s)"}


def load_set(feat: str, split: str):
    out = {}
    for f in sorted(glob.glob(os.path.join(PKG_ROOT, "results", "features", feat, "*.npz"))):
        if os.path.basename(f).startswith("_"):
            continue
        d = np.load(f, allow_pickle=True)
        if split != "all" and str(d["split"]) != split:
            continue
        out[os.path.basename(f)[:-4]] = (sigmoid(d["logits"].astype(np.float32)), (d["labels"] > 0).astype(np.int8))
    return out


def measures(b: np.ndarray, step_s: float) -> Dict[str, float]:
    lens = bouts(b)
    dur_min = len(b) * step_s / 60.0
    return {"pct_time": 100.0 * b.mean() if len(b) else 0.0,
            "n_bouts_per_min": len(lens) / dur_min if dur_min > 0 else 0.0,
            "mean_bout_s": float(lens.mean()) * step_s if len(lens) else np.nan}


def boot_ci(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0):
    """95% CI of mean(a) - mean(b), resampling videos within each group."""
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    diffs = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def analyse(name: str, data, thr: np.ndarray, class_names: List[str], step_s: float, post=None):
    rows = []
    for key, (P, Y) in data.items():
        meta = parse_name(key)
        if meta["condition"] not in ("CONT", "LBN"):
            continue
        pred = apply_post(P, thr, post) if post else (P >= thr.reshape(1, -1)).astype(np.int8)
        for k, c in enumerate(class_names):
            if c == "background":
                continue
            mt, mp = measures(Y[:, k], step_s), measures(pred[:, k], step_s)
            for m in MEASURES:
                rows.append({"set": name, "video": key, "condition": meta["condition"], "cage": meta["cage"],
                             "behavior": c, "measure": m, "true": mt[m], "pred": mp[m],
                             "error": mp[m] - mt[m] if not (np.isnan(mp[m]) or np.isnan(mt[m])) else np.nan})
    df = pd.DataFrame(rows)

    summ = []
    for (c, m), g in df.groupby(["behavior", "measure"], sort=False):
        L, C = g[g.condition == "LBN"], g[g.condition == "CONT"]
        et = L["true"].mean() - C["true"].mean()
        ep = L["pred"].mean() - C["pred"].mean()
        # distortion = mean_LBN(error) - mean_CONT(error), error = pred - true of the SAME video.
        # Point estimate and CI use the same videos (for mean_bout_s, videos where both true and
        # predicted bouts exist), so the estimate always lies inside its CI.
        eL, eC = L["error"].to_numpy(float), C["error"].to_numpy(float)
        dist = np.nanmean(eL) - np.nanmean(eC) if (~np.isnan(eL)).any() and (~np.isnan(eC)).any() else np.nan
        lo, hi = boot_ci(eL, eC)
        summ.append({"set": name, "behavior": c, "measure": m, "n_LBN": len(L), "n_CONT": len(C),
                     "CONT_true": C["true"].mean(), "LBN_true": L["true"].mean(),
                     "effect_true": et, "effect_pred": ep, "distortion": dist,
                     "dist_ci_lo": lo, "dist_ci_hi": hi,
                     "significant": bool(not np.isnan(lo) and (lo > 0 or hi < 0)),
                     "sign_flip": bool(np.sign(et) != np.sign(ep) and abs(et) > 1e-9 and abs(ep) > 1e-9)})
    return df, pd.DataFrame(summ)


def frame_metrics(data, class_names, thr, post=None) -> pd.DataFrame:
    from .metrics import per_class_map_auroc
    rows = []
    for cond in ("CONT", "LBN"):
        ks = [k for k in data if parse_name(k)["condition"] == cond]
        if not ks:
            continue
        P = np.concatenate([data[k][0] for k in ks]); Y = np.concatenate([data[k][1] for k in ks])
        mm = per_class_map_auroc(P, Y)
        pred = (np.concatenate([apply_post(data[k][0], thr, post) for k in ks]) if post
                else (P >= thr.reshape(1, -1)).astype(np.int8)).astype(bool)
        for i, c in enumerate(class_names):
            if c == "background":
                continue
            tp = int((pred[:, i] & (Y[:, i] == 1)).sum()); fp = int((pred[:, i] & (Y[:, i] == 0)).sum())
            fn = int((~pred[:, i] & (Y[:, i] == 1)).sum())
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
            rows.append({"condition": cond, "behavior": c, "support": int(Y[:, i].sum()),
                         "mAP": float(mm["mAP"][i]), "F1": f1})
    return pd.DataFrame(rows)


def fmt(x, d=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["SEQ_r2plus1d_versatile:test", "SEQ_heldout_champion:all"],
                    help="feature caches as FEAT:SPLIT (split = train|val|test|all)")
    ap.add_argument("--thresholds", default="val", help="val | fixed | auto | file.json (as in predict)")
    ap.add_argument("--thresholds-file", default="results/champion_thresholds.json")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--postprocess", default="", help="bout post-processing JSON (postprocess fit)")
    ap.add_argument("--tag", default="", help="suffix of the output files (condition_bias_report<_tag>.md ...)")
    a = ap.parse_args()

    thr_file = a.thresholds_file if os.path.isabs(a.thresholds_file) else os.path.join(PKG_ROOT, a.thresholds_file)
    class_names = json.load(open(thr_file, encoding="utf-8"))["class_names"]
    post = load_params(os.path.join(PKG_ROOT, a.postprocess), class_names) if a.postprocess else None
    step_s = a.stride / a.fps
    all_rows, all_summ, lines = [], [], []
    lines += ["# ¿Distorsiona el modelo la comparación LBN vs CONT?", "",
              "Para cada medida: efecto real (anotación) = media LBN − media CONT; efecto del modelo = lo mismo "
              "con las predicciones. **Distorsión = efecto modelo − efecto real**, con IC 95 % bootstrap sobre "
              "vídeos. ⚠️ = el IC excluye 0 (el modelo cambia la diferencia entre condiciones); "
              "🔄 = el modelo invierte el signo del efecto.", "",
              "Los vídeos de una misma cage no son independientes, así que con pocas cages el IC es optimista.", ""]
    for spec in a.sets:
        feat, split = spec.split(":") if ":" in spec else (spec, "all")
        data = load_set(feat, split)
        if not data:
            print(f"[bias] no videos for {spec}")
            continue
        thr, desc = pick_thresholds(a.thresholds, [p for p, _ in data.values()], thr_file, len(class_names))
        name = f"{feat}:{split}"
        df, summ = analyse(name, data, thr, class_names, step_s, post)
        all_rows.append(df); all_summ.append(summ)
        conds = df.drop_duplicates("video").groupby("condition").agg(videos=("video", "size"), cages=("cage", "nunique"))
        lines += [f"## {name}", "", f"Umbrales: {desc}. " + (f"Posprocesado de bouts: {a.postprocess}. " if post else "") +
                  ", ".join(f"{r.Index}: {r.videos} vídeos / {r.cages} cages" for r in conds.itertuples()), ""]

        fm = frame_metrics(data, class_names, thr, post).pivot(index="behavior", columns="condition", values=["mAP", "F1"])
        lines += ["### Calidad por frame según condición", "", "| clase | fiabilidad | mAP CONT | mAP LBN | F1 CONT | F1 LBN |",
                  "|---|---|---|---|---|---|"]
        for c in [c for c in class_names if c != "background"]:
            g = lambda col, cond: fm.loc[c, (col, cond)] if (col, cond) in fm.columns and c in fm.index else np.nan
            lines.append(f"| {c} | {RELIABILITY.get(c, '')} | {fmt(g('mAP','CONT'))} | {fmt(g('mAP','LBN'))} | "
                         f"{fmt(g('F1','CONT'))} | {fmt(g('F1','LBN'))} |")
        lines += [""]
        for m, label in MEASURES.items():
            s = summ[summ.measure == m]
            lines += [f"### {label}", "", "| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |",
                      "|---|---|---|---|---|---|---|"]
            for r in s.itertuples():
                flag = ("⚠️" if r.significant else "") + (" 🔄" if r.sign_flip else "")
                lines.append(f"| {r.behavior} | {fmt(r.CONT_true)} | {fmt(r.LBN_true)} | {fmt(r.effect_true)} | "
                             f"{fmt(r.effect_pred)} | {fmt(r.distortion)} [{fmt(r.dist_ci_lo)}, {fmt(r.dist_ci_hi)}] | {flag} |")
            lines += [""]

    if not all_summ:
        raise SystemExit("[bias] nothing analysed")
    sfx = f"_{a.tag}" if a.tag else ""
    out_md = os.path.join(PKG_ROOT, "results", f"condition_bias_report{sfx}.md")
    pd.concat(all_rows).to_csv(os.path.join(PKG_ROOT, "results", f"condition_bias_per_video{sfx}.csv"), index=False)
    pd.concat(all_summ).to_csv(os.path.join(PKG_ROOT, "results", f"condition_bias_summary{sfx}.csv"), index=False)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[bias] -> {out_md}")


if __name__ == "__main__":
    main()
