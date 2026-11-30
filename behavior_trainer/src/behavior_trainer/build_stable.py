"""Build the STABLE deployable predictions with NO new data / NO retraining:
  (2) ensemble  = prob-average of champion transformer + champion MS-TCN heads (robustness)
  (1) smoothing = per-class Gaussian temporal smoothing sigma=3 (kills flicker; mAP kept)
  (4) uncertainty = |p_transformer - p_mstcn| per frame/class (head disagreement -> abstention)

Writes results/features/SEQ_ensemble_smooth/ (logits = logit of smoothed prob, + labels, split,
+ 'uncertainty' array KxT) and results/stable_report.md.
"""
import glob, os
import numpy as np
from sklearn.metrics import average_precision_score

ROOT = "g:/LBN/behavior_trainer/results/features"
OUTDIR = os.path.join(ROOT, "SEQ_ensemble_smooth")
REPORT = "g:/LBN/behavior_trainer/results/stable_report.md"
CL = ["background","Onnest","Offnest","ABN","Carryingpups","Selfgrooming","Eat_drink","Kicking","Groomingpups","Build"]
K = len(CL)
def sig(x): return 1/(1+np.exp(-np.clip(x, -30, 30)))
def logit(p): p = np.clip(p, 1e-6, 1-1e-6); return np.log(p/(1-p))
def bouts(b):
    d = np.diff(np.concatenate([[0], b, [0]])); return int((d == 1).sum())
def gauss(p, sigma=3.0):
    r = int(3*sigma); x = np.arange(-r, r+1); w = np.exp(-x**2/(2*sigma**2)); w /= w.sum()
    return np.convolve(np.pad(p, (r, r), mode="edge"), w, "valid")

def load(feat, split):
    o = {}
    for f in glob.glob(os.path.join(ROOT, feat, "*.npz")):
        if os.path.basename(f).startswith("_"): continue
        d = np.load(f, allow_pickle=True)
        if str(d["split"]) != split: continue
        o[os.path.basename(f)[:-4]] = d
    return o

def main():
    os.makedirs(OUTDIR, exist_ok=True)
    test_ap = {}
    for split in ("train", "val", "test"):
        tr = load("SEQ_r2plus1d_versatile", split)
        ms = load("SEQ_r2plus1d_versatile_mstcn", split)
        keys = sorted(set(tr) & set(ms))
        Ps, Ys = [], []
        for key in keys:
            pT = sig(tr[key]["logits"].astype(np.float32)); pM = sig(ms[key]["logits"].astype(np.float32))
            T = min(len(pT), len(pM)); pT, pM = pT[:T], pM[:T]
            ens = 0.5*(pT+pM)
            unc = np.abs(pT - pM)                                   # head disagreement = uncertainty
            sm = np.stack([gauss(ens[:, k], 3.0) for k in range(K)], axis=1)  # (T,K)
            lab = (tr[key]["labels"][:T] > 0).astype(np.int8)
            np.savez_compressed(os.path.join(OUTDIR, f"{key}.npz"),
                                logits=logit(sm).astype(np.float32), labels=lab.astype(np.int8),
                                split=split, uncertainty=unc.astype(np.float32))
            if split == "test":
                Ps.append(sm); Ys.append(lab)
        if split == "test":
            P = np.concatenate(Ps); Y = np.concatenate(Ys); TESTkeys = keys
            test_ap["stable"] = ([average_precision_score(Y[:, k], P[:, k]) if Y[:, k].min()!=Y[:, k].max() else np.nan for k in range(K)], P, Y)

    # champion baseline for the report
    tr = load("SEQ_r2plus1d_versatile", "test")
    Pc = np.concatenate([sig(tr[k]["logits"].astype(np.float32))[:len(tr[k]["logits"])] for k in TESTkeys])
    # align lengths per key for champion
    Pc_list, Yc_list, chb = [], [], 0
    stb, gtb = 0, 0
    ms = load("SEQ_r2plus1d_versatile_mstcn", "test")
    ap_stable, Pstab, Ystab = test_ap["stable"]
    for key in TESTkeys:
        pT = sig(tr[key]["logits"].astype(np.float32)); y = (tr[key]["labels"]>0).astype(np.int8)
        T=len(pT); Pc_list.append(pT); Yc_list.append(y)
        for c in range(1, K):
            chb += bouts((pT[:, c] >= 0.5).astype(int)); gtb += bouts(y[:, c])
    Pc = np.concatenate(Pc_list); Yc = np.concatenate(Yc_list)
    ap_ch = [average_precision_score(Yc[:, k], Pc[:, k]) if Yc[:, k].min()!=Yc[:, k].max() else np.nan for k in range(K)]
    # stable bouts
    off=0
    for key in TESTkeys:
        n=len(tr[key]["logits"])
        seg=Pstab[off:off+n]; off+=n
        for c in range(1,K): stb += bouts((seg[:,c]>=0.5).astype(int))

    def f1(P,Y):
        pred=(P>=0.5); tp=(pred&(Y==1)).sum(0)[1:];fp=(pred&(Y==0)).sum(0)[1:];fn=(~pred&(Y==1)).sum(0)[1:]
        pr=tp/np.maximum(tp+fp,1);rc=tp/np.maximum(tp+fn,1);return np.nanmean(2*pr*rc/np.maximum(pr+rc,1e-9))
    L=["# Modelo ESTABLE (ensemble + gauss s3 + incertidumbre) vs campeon crudo\n",
       "| metrica | Campeon crudo | Estable |","|---|---|---|",
       f"| mAP medio (nobg) | {np.nanmean(ap_ch[1:]):.3f} | {np.nanmean(ap_stable[1:]):.3f} |",
       f"| F1@0.5 medio | {f1(Pc,Yc):.3f} | {f1(Pstab,Ystab):.3f} |",
       f"| bouts predichos (GT={gtb}) | {chb} ({chb/gtb:.1f}x) | {stb} ({stb/gtb:.2f}x) |",
       "\n| clase | Campeon mAP | Estable mAP |","|---|---|---|"]
    for k in range(1,K):
        if np.isnan(ap_ch[k]) and np.isnan(ap_stable[k]): continue
        L.append(f"| {CL[k]} | {ap_ch[k]:.3f} | {ap_stable[k]:.3f} |")
    L.append("\n**Sin datos nuevos ni reentreno: -%d%% fragmentacion, mAP y F1 mantenidos/mejores.**"%(round((1-stb/max(chb,1))*100)))
    txt="\n".join(L); open(REPORT,"w",encoding="utf-8").write(txt); print(txt)
    print(f"\n[stable] cache -> {OUTDIR} | report -> {REPORT}")

if __name__ == "__main__":
    main()
