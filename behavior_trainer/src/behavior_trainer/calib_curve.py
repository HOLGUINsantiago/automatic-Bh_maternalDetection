"""How many ANNOTATED frames are needed for a good per-class threshold calibration on new cages?

Learning curve on the held-out OOD cache (SEQ_heldout_champion): fit per-class thresholds on a small
labelled subset, measure macro-F1 on the rest. Two regimes:
  - frame-random  : calibration frames drawn at random (frames from the same videos as the test -> OPTIMISTIC,
                    because frames within a video are correlated)
  - video-disjoint: calibrate on M whole videos, test on the OTHER videos -> REALISTIC ("annotate M new clips")
Baselines: fixed 0.5, auto (label-free prior-matching), oracle (thresholds fit on ALL held-out = ceiling).
Rare classes with <min_pos positives in the calib subset fall back to the label-free auto threshold.
"""
import glob, os
import numpy as np

ROOT = "g:/LBN/behavior_trainer/results/features"
OUT = "g:/LBN/behavior_trainer/results/calib_frames_needed.md"
CLASSES = ["background","Onnest","Offnest","ABN","Carryingpups","Selfgrooming","Eat_drink","Kicking","Groomingpups","Build"]
EVAL = ["Onnest","Offnest","ABN","Selfgrooming","Eat_drink","Build"]   # well-supported classes for macro-F1
EVAL_K = [CLASSES.index(c) for c in EVAL]
GRID = np.linspace(0.02, 0.98, 49)
RNG = np.random.default_rng(0)

def sig(x): return 1/(1+np.exp(-np.clip(x,-30,30)))

def load_perkey(feat):
    out={}
    for f in glob.glob(os.path.join(ROOT,feat,"*.npz")):
        if os.path.basename(f).startswith("_"): continue
        d=np.load(f,allow_pickle=True)
        out[os.path.basename(f)[:-4]]=(sig(d["logits"].astype(np.float32)),(d["labels"]>0).astype(np.int8))
    return out

def train_priors(train_feat="r2plus1d_versatile"):
    Y=[]
    for f in glob.glob(os.path.join(ROOT,train_feat,"*.npz")):
        if os.path.basename(f).startswith("_"): continue
        d=np.load(f,allow_pickle=True)
        if str(d["split"])!="train": continue
        Y.append((d["labels"]>0).astype(np.int8))
    return np.concatenate(Y).mean(0)

def auto_thr(P, priors):
    K=P.shape[1]; t=np.full(K,0.5)
    for k in range(K):
        pr=priors[k]
        if pr<=0: t[k]=1.01
        elif pr>=1: t[k]=0.0
        else: t[k]=float(np.quantile(P[:,k],1-pr))
    return t

def fit_thr(Pc,Yc,fallback,min_pos=8):
    K=Pc.shape[1]; t=fallback.copy()
    for k in range(K):
        if Yc[:,k].sum()<min_pos: continue          # too few positives -> keep label-free fallback
        y=Yc[:,k]; p=Pc[:,k]; best=-1;bt=0.5
        for g in GRID:
            pred=p>=g; tp=(pred&(y==1)).sum();fp=(pred&(y==0)).sum();fn=(~pred&(y==1)).sum()
            f1=2*tp/max(2*tp+fp+fn,1)
            if f1>best: best,bt=f1,g
        t[k]=bt
    return t

def macro_f1(P,Y,thr):
    fs=[]
    for k in EVAL_K:
        if Y[:,k].sum()==0: continue
        pred=P[:,k]>=thr[k]; tp=(pred&(Y[:,k]==1)).sum();fp=(pred&(Y[:,k]==0)).sum();fn=(~pred&(Y[:,k]==1)).sum()
        fs.append(2*tp/max(2*tp+fp+fn,1))
    return float(np.mean(fs)) if fs else float('nan')

def main():
    data=load_perkey("SEQ_heldout_champion")
    keys=sorted(data)
    priors=train_priors()
    Pall=np.concatenate([data[k][0] for k in keys]); Yall=np.concatenate([data[k][1] for k in keys])
    at=auto_thr(Pall,priors)
    # baselines
    f_fixed=macro_f1(Pall,Yall,np.full(len(CLASSES),0.5))
    f_auto=macro_f1(Pall,Yall,at)
    f_oracle=macro_f1(Pall,Yall,fit_thr(Pall,Yall,at,min_pos=1))
    L=[f"# Cuantos frames anotados para calibrar (held-out OOD, macro-F1 sobre {','.join(EVAL)})",
       f"total frames held-out: {len(Yall)} | videos: {len(keys)}\n",
       f"- Fijo 0.5: **{f_fixed:.3f}**",
       f"- Auto (label-free): **{f_auto:.3f}**",
       f"- Oraculo (umbral en TODO el held-out, techo): **{f_oracle:.3f}**\n",
       "## A) Frame-aleatorio (optimista: frames correlacionados)",
       "| frames calib | macro-F1 (media±std) | % del oraculo |","|---|---|---|"]
    R=20
    for N in [50,100,200,500,1000,2000,4000]:
        if N>=len(Yall): break
        fs=[]
        for _ in range(R):
            idx=RNG.choice(len(Yall),N,replace=False); mask=np.ones(len(Yall),bool);mask[idx]=False
            th=fit_thr(Pall[idx],Yall[idx],at)
            fs.append(macro_f1(Pall[mask],Yall[mask],th))
        fs=np.array(fs); L.append(f"| {N} | {fs.mean():.3f} ± {fs.std():.3f} | {100*fs.mean()/f_oracle:.0f}% |")
    # B) video-disjoint
    L+=["\n## B) Video-disjunto (realista: calibrar en M videos, medir en los otros)",
        "| videos calib (~frames) | macro-F1 (media±std) | % del oraculo |","|---|---|---|"]
    for M in [1,2,3,5,8,12]:
        if M>=len(keys): break
        fs=[]
        for _ in range(R):
            ck=list(RNG.choice(keys,M,replace=False)); tk=[k for k in keys if k not in ck]
            Pc=np.concatenate([data[k][0] for k in ck]);Yc=np.concatenate([data[k][1] for k in ck])
            Pt=np.concatenate([data[k][0] for k in tk]);Yt=np.concatenate([data[k][1] for k in tk])
            th=fit_thr(Pc,Yc,at); fs.append(macro_f1(Pt,Yt,th))
        fs=np.array(fs); avgf=int(np.mean([sum(len(data[k][0]) for k in [kk]) for kk in keys])*M)
        L.append(f"| {M} (~{avgf}) | {fs.mean():.3f} ± {fs.std():.3f} | {100*fs.mean()/f_oracle:.0f}% |")
    # per-class positives available (support planning)
    L+=["\n## Soporte por clase en held-out (positivos disponibles)","| clase | frames+ | prior train |","|---|---|---|"]
    for k in range(1,len(CLASSES)):
        L.append(f"| {CLASSES[k]} | {int(Yall[:,k].sum())} | {priors[k]:.3f} |")
    txt="\n".join(L); open(OUT,"w",encoding="utf-8").write(txt); print(txt); print(f"\n-> {OUT}")

if __name__=="__main__":
    main()
