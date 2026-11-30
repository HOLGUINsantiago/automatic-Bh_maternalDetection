"""AUTOMATIC (label-free) calibration for OOD deployment.

On new cages the champion RANKS behaviours well (high AUROC) but a fixed 0.5 threshold over/under-fires
because the score distribution shifts. This calibrator picks per-class thresholds WITHOUT any held-out
labels, using only (a) the model's scores on the new videos and (b) the TRAINING class priors:

  threshold_k = quantile of the new-set scores for class k at (1 - prior_k)
             -> the fraction of frames predicted positive matches the training frequency of that class.

Deployment-usable: needs no annotations on the new cohort. Held-out labels here are used ONLY to MEASURE
the recovery (F1/precision/recall), never to fit the thresholds.

    python -m behavior_trainer.auto_calibrate feat=SEQ_heldout_champion train_feat=r2plus1d_versatile
"""
import glob, os, sys
import numpy as np

ROOT = "g:/LBN/behavior_trainer/results/features"
REPORT = "g:/LBN/behavior_trainer/results/autocalib_report.md"
CLASSES = ["background","Onnest","Offnest","ABN","Carryingpups","Selfgrooming","Eat_drink","Kicking","Groomingpups","Build"]

def sig(x): return 1/(1+np.exp(-np.clip(x,-30,30)))

def load_split(feat, split=None):
    P=[];Y=[]
    for f in glob.glob(os.path.join(ROOT,feat,"*.npz")):
        if os.path.basename(f).startswith("_"): continue
        d=np.load(f,allow_pickle=True)
        if split and str(d["split"])!=split: continue
        P.append(sig(d["logits"].astype(np.float32))); Y.append((d["labels"]>0).astype(np.int8))
    return np.concatenate(P),np.concatenate(Y)

def prf(P,Y,thr):
    pred=P>=thr.reshape(1,-1)
    tp=(pred&(Y==1)).sum(0).astype(float); fp=(pred&(Y==0)).sum(0).astype(float); fn=(~pred&(Y==1)).sum(0).astype(float)
    prec=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=(tp+fp)>0)
    rec=np.divide(tp,tp+fn,out=np.zeros_like(tp),where=(tp+fn)>0)
    f1=np.divide(2*prec*rec,prec+rec,out=np.zeros_like(tp),where=(prec+rec)>0)
    return prec,rec,f1

def auto_thresholds(P_new, priors):
    """Label-free per-class thresholds: score-quantile at (1-prior) so predicted rate ~= training prior."""
    K=P_new.shape[1]; thr=np.full(K,0.5)
    for k in range(K):
        pr=float(priors[k])
        if pr<=0: thr[k]=1.01; continue           # class never seen in train -> predict none
        if pr>=1: thr[k]=0.0; continue
        thr[k]=float(np.quantile(P_new[:,k], 1.0-pr))
    return thr

def main():
    kv=dict(a.split("=",1) for a in sys.argv[1:] if "=" in a)
    feat=kv.get("feat","SEQ_heldout_champion")
    train_feat=kv.get("train_feat","r2plus1d_versatile")
    # training priors (from labels of the train split)
    _,Ytr=load_split(train_feat,"train")
    priors=Ytr.mean(0)
    # new-set scores + labels (labels only to MEASURE)
    P,Y=load_split(feat)
    thr_fixed=np.full(len(CLASSES),0.5)
    thr_auto=auto_thresholds(P,priors)
    p0,r0,f0=prf(P,Y,thr_fixed)
    p1,r1,f1=prf(P,Y,thr_auto)
    lines=[f"# Calibracion AUTOMATICA (label-free) sobre {feat}", f"priors de {train_feat} (train). Umbral auto = cuantil(1-prior).\n"]
    lines.append("| clase | prior | thr_auto | F1 fijo0.5 | F1 auto | Δ | prec fijo | prec auto | rec fijo | rec auto |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    idx=[k for k in range(1,len(CLASSES)) if Y[:,k].sum()>0]
    for k in idx:
        lines.append(f"| {CLASSES[k]} | {priors[k]:.3f} | {thr_auto[k]:.2f} | {f0[k]:.3f} | {f1[k]:.3f} | {f1[k]-f0[k]:+.3f} | {p0[k]:.2f} | {p1[k]:.2f} | {r0[k]:.2f} | {r1[k]:.2f} |")
    mf0=float(np.mean([f0[k] for k in idx])); mf1=float(np.mean([f1[k] for k in idx]))
    lines.append(f"\n**F1 medio: fijo0.5 {mf0:.3f} -> auto {mf1:.3f} (Δ {mf1-mf0:+.3f})**")
    lines.append("\n(mAP no cambia: es threshold-free. Esto recupera el PUNTO DE OPERACION -> etograma/bouts sanos sin etiquetas nuevas.)")
    txt="\n".join(lines); open(REPORT,"w",encoding="utf-8").write(txt); print(txt); print(f"\n-> {REPORT}")

if __name__=="__main__":
    main()
