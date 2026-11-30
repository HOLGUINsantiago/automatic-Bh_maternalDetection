"""Honest metrics on the HELD-OUT OOD set (new cages). Reads a SEQ prediction cache over the held-out
videos and scores it against the held-out annotations. Writes results/heldout_report.md.

    python -m behavior_trainer.heldout_eval feat=SEQ_heldout_champion
"""
import glob, os, sys
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = "g:/LBN/behavior_trainer/results/features"
REPORT = "g:/LBN/behavior_trainer/results/heldout_report.md"
CLASSES = ["background","Onnest","Offnest","ABN","Carryingpups","Selfgrooming","Eat_drink","Kicking","Groomingpups","Build"]
INDIST = {"Onnest":0.995,"Offnest":0.993,"ABN":0.895,"Selfgrooming":0.727,"Eat_drink":0.961,"Groomingpups":0.376,"Build":0.707}  # champion transformer in-dist test mAP

def sig(x): return 1/(1+np.exp(-np.clip(x,-30,30)))

def main():
    kv = dict(a.split("=",1) for a in sys.argv[1:] if "=" in a)
    feat = kv.get("feat","SEQ_heldout_champion")
    fs=[f for f in glob.glob(os.path.join(ROOT,feat,"*.npz")) if not os.path.basename(f).startswith("_")]
    if not fs:
        print(f"[heldout] no hay cache {feat}"); return
    P=[];Y=[]; nvid=0
    for f in fs:
        d=np.load(f,allow_pickle=True); nvid+=1
        P.append(sig(d["logits"].astype(np.float32))); Y.append((d["labels"]>0).astype(np.int8))
    P=np.concatenate(P);Y=np.concatenate(Y)
    lines=[f"# Held-out OOD (cages nuevos C4-*): {feat}", f"{nvid} videos, {len(Y)} frames\n"]
    lines.append("| clase | support(frames) | mAP OOD | in-dist | Δ | AUROC | prec@.5 | rec@.5 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    maps=[]
    for k in range(1,len(CLASSES)):
        y=Y[:,k]; p=P[:,k]; sup=int(y.sum())
        if y.min()==y.max():
            lines.append(f"| {CLASSES[k]} | {sup} | n/a | - | - | n/a | - | - |"); continue
        mp=average_precision_score(y,p); au=roc_auc_score(y,p)
        pred=p>=0.5; tp=int((pred&(y==1)).sum()); fp=int((pred&(y==0)).sum()); fn=int((~pred&(y==1)).sum())
        prec=tp/max(tp+fp,1); rec=tp/max(tp+fn,1)
        ind=INDIST.get(CLASSES[k]); dind=f"{mp-ind:+.3f}" if ind else "-"
        inds=f"{ind:.3f}" if ind else "-"
        maps.append(mp)
        lines.append(f"| {CLASSES[k]} | {sup} | {mp:.3f} | {inds} | {dind} | {au:.3f} | {prec:.3f} | {rec:.3f} |")
    mean=float(np.mean(maps)) if maps else float('nan')
    lines.append(f"\n**mAP medio OOD (clases con soporte): {mean:.3f}**  (in-dist campeon ~0.707)")
    lines.append("\nNota: clases sin soporte en held-out = no evaluables aqui. La caida OOD vs in-dist mide generalizacion a cages nuevos.")
    txt="\n".join(lines)
    open(REPORT,"w",encoding="utf-8").write(txt)
    print(txt); print(f"\n[heldout] -> {REPORT}")

if __name__=="__main__":
    main()
