"""REALISTIC calibration: in a normal new cohort, ~200 random labelled frames mostly contain COMMON
behaviours (rare ones almost never show up in a random-frame GUI session). So calibration can only fit
thresholds for the NON-RARE classes; rare classes stay on the label-free auto threshold (their real gain
needs TRAINING data, not calibration).

This measures, on the held-out champion cache, how well the NON-RARE classes calibrate from N random
frames, with rare classes left on auto. (This held-out is deliberately rare-heavy for a hard test; the
non-rare score distribution still stands in for a normal cohort's common behaviours.)

    python -m behavior_trainer.calib_realistic
"""
import glob, os
import numpy as np

ROOT = "g:/LBN/behavior_trainer/results/features"
OUT = "g:/LBN/behavior_trainer/results/calib_realistic.md"
CLASSES = ["background","Onnest","Offnest","ABN","Carryingpups","Selfgrooming","Eat_drink","Kicking","Groomingpups","Build"]
GRID = np.linspace(0.02, 0.98, 49)
RNG = np.random.default_rng(0)

def sig(x): return 1/(1+np.exp(-np.clip(x,-30,30)))

def load(feat, split=None):
    P=[];Y=[]
    for f in glob.glob(os.path.join(ROOT,feat,"*.npz")):
        if os.path.basename(f).startswith("_"): continue
        d=np.load(f,allow_pickle=True)
        if split and str(d["split"])!=split: continue
        P.append(sig(d["logits"].astype(np.float32))); Y.append((d["labels"]>0).astype(np.int8))
    return np.concatenate(P),np.concatenate(Y)

def auto_thr(P, priors):
    K=P.shape[1]; t=np.full(K,0.5)
    for k in range(K):
        pr=priors[k]
        t[k]=1.01 if pr<=0 else (0.0 if pr>=1 else float(np.quantile(P[:,k],1-pr)))
    return t

def f1_at(p,y,t):
    pred=p>=t; tp=(pred&(y==1)).sum();fp=(pred&(y==0)).sum();fn=(~pred&(y==1)).sum()
    return 2*tp/max(2*tp+fp+fn,1)

def fit_one(p,y):
    best=-1;bt=0.5
    for g in GRID:
        f=f1_at(p,y,g)
        if f>best: best,bt=f,g
    return bt

def main():
    _,Ytr=load("r2plus1d_versatile","train"); priors=Ytr.mean(0)
    P,Y=load("SEQ_heldout_champion")
    at=auto_thr(P,priors)
    NONRARE=[k for k in range(1,len(CLASSES)) if priors[k]>=0.05]   # common enough to appear in random frames
    RARE=[k for k in range(1,len(CLASSES)) if 0<priors[k]<0.05]
    def macro(th,ks):
        v=[f1_at(P[:,k],Y[:,k],th[k]) for k in ks if Y[:,k].sum()>0]; return float(np.mean(v)) if v else float('nan')
    thr05=np.full(len(CLASSES),0.5)
    L=[f"# Calibracion REALISTA: 200 frames aleatorios calibran solo NO-RARAS",
       f"No-raras (prior>=0.05): {', '.join(CLASSES[k] for k in NONRARE)}",
       f"Raras (prior<0.05, se quedan en auto): {', '.join(CLASSES[k] for k in RARE)}\n",
       f"Baseline no-raras -> fijo0.5: **{macro(thr05,NONRARE):.3f}** | auto label-free: **{macro(at,NONRARE):.3f}** | oraculo: **{macro({k:fit_one(P[:,k],Y[:,k]) for k in NONRARE},NONRARE) if False else 0:.3f}**"]
    # oracle non-rare
    orc=thr05.copy()
    for k in NONRARE: orc[k]=fit_one(P[:,k],Y[:,k])
    L[-1]=f"Baseline no-raras -> fijo0.5: **{macro(thr05,NONRARE):.3f}** | auto label-free: **{macro(at,NONRARE):.3f}** | oraculo(no-raras): **{macro(orc,NONRARE):.3f}**"
    # N sweep, calibrate ONLY non-rare, rare stays auto
    R=30
    L+=["\n## N frames aleatorios -> macro-F1 NO-RARAS (raras en auto)","| frames | macro-F1 no-raras (media±std) | % oraculo |","|---|---|---|"]
    per200={k:[] for k in NONRARE}
    for N in [50,100,200,400,800]:
        if N>=len(Y): break
        fs=[]
        for _ in range(R):
            idx=RNG.choice(len(Y),N,replace=False); mask=np.ones(len(Y),bool);mask[idx]=False
            th=at.copy()
            for k in NONRARE:
                if Y[idx,k].sum()>=8: th[k]=fit_one(P[idx,k],Y[idx,k])   # enough positives -> calibrate
            fs.append(macro(th,NONRARE))
            if N==200:
                for k in NONRARE: per200[k].append(f1_at(P[mask,k],Y[mask,k],th[k]))
        fs=np.array(fs); orcm=macro(orc,NONRARE)
        L.append(f"| {N} | {fs.mean():.3f} ± {fs.std():.3f} | {100*fs.mean()/orcm:.0f}% |")
    # per-class at 200
    L+=["\n## Por clase NO-RARA con 200 frames (F1 medio sobre repeticiones)","| clase | prior | pos en 200 (~) | F1 fijo0.5 | F1 auto | F1 con 200 |","|---|---|---|---|---|---|"]
    for k in NONRARE:
        pos200=int(priors[k]*200)
        L.append(f"| {CLASSES[k]} | {priors[k]:.3f} | ~{pos200} | {f1_at(P[:,k],Y[:,k],0.5):.3f} | {f1_at(P[:,k],Y[:,k],at[k]):.3f} | {np.mean(per200[k]):.3f} |")
    L+=["\n## Raras (se quedan en auto — su mejora necesita DATOS DE ENTRENAMIENTO)","| clase | prior | F1 auto |","|---|---|---|"]
    for k in RARE:
        if Y[:,k].sum()==0: continue
        L.append(f"| {CLASSES[k]} | {priors[k]:.3f} | {f1_at(P[:,k],Y[:,k],at[k]):.3f} |")
    txt="\n".join(L); open(OUT,"w",encoding="utf-8").write(txt); print(txt); print(f"\n-> {OUT}")

if __name__=="__main__":
    main()
