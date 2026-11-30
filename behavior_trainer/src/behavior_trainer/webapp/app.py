"""behavior_trainer web GUI (FastAPI). Review predictions vs ground truth on an ethogram
timeline, browse the leaderboard, and launch inference / training jobs.

Run:  python -m behavior_trainer.webapp.app          (serves http://127.0.0.1:8000)
or:   uvicorn behavior_trainer.webapp.app:app --port 8000

Data sources (no re-inference needed for review):
  - videos:        DATA/<key>/<key>.mp4                       (streamed with HTTP range)
  - ethogram:      results/features/<feat>/<key>.npz          (logits=pred, labels=GT, stride 4)
  - leaderboard:   results/runs.sqlite
Jobs (inference/training) are launched as background subprocesses of the existing CLIs.
"""

import glob
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from typing import Optional

import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))  # behavior_trainer/
SRC_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))                   # src/
HERE = os.path.dirname(__file__)
CONFIGS = os.path.join(PKG_ROOT, "configs")


def _load_project_cfg():
    with open(os.path.join(CONFIGS, "data", "maternal.yaml"), encoding="utf-8") as f:
        d = yaml.safe_load(f)
    return d


PROJ = _load_project_cfg()
CLASS_NAMES = list(PROJ["class_names"])
DATA_PATH = PROJ["data_path"]
# search these roots for a video/labels (training DATA + held-out / new cohorts). Add more here.
DATA_ROOTS = [DATA_PATH, "G:/LBN/heldout_test/DATA"]
DATA_ROOTS = [d for d in DATA_ROOTS if os.path.isdir(d)]
EXTRACT_STRIDE = int(PROJ.get("extract_stride", 4))
FEATURES_DIR = os.path.join(PKG_ROOT, "results", "features")
DB = os.path.join(PKG_ROOT, "results", "runs.sqlite")

# distinct, colour-blind-ish palette (index 0 = background = grey)
PALETTE = ["#888888", "#4C78A8", "#F58518", "#E45756", "#72B7B2", "#54A24B",
           "#EECA3B", "#B279A2", "#FF9DA6", "#9D755D"]

app = FastAPI(title="behavior_trainer GUI")
_JOBS = {}      # job_id -> {cmd, log, proc, started}
_THRESH = {}    # feat -> per-class thresholds (F1-optimal on that cache's val split)


def _val_thresholds(feat: str):
    """Per-class decision thresholds, calibrated on the VAL split — but ONLY override the default
    0.5 for a class where it genuinely helps: the class must be UNDER-detected at 0.5 (val
    recall < 0.5) AND the recall-favouring threshold must still be reasonably precise (val
    precision >= 0.5). Otherwise keep 0.5. (Empirically this keeps ~all classes at 0.5 for the
    current model — a low threshold on weak classes just explodes false positives.)"""
    if feat in _THRESH:
        return _THRESH[feat]
    from ..metrics import optimal_thresholds
    ps, ys = [], []
    for f in glob.glob(os.path.join(FEATURES_DIR, feat, "*.npz")):
        if os.path.basename(f).startswith("_"):
            continue
        d = np.load(f, allow_pickle=True)
        if str(d["split"]) != "val":
            continue
        ps.append(1.0 / (1.0 + np.exp(-d["logits"].astype(np.float32))))
        ys.append((d["labels"] > 0).astype(np.int8))
    K = len(CLASS_NAMES)
    thr = np.full(K, 0.5, dtype=np.float32)
    if ps:
        P = np.concatenate(ps, 0); Y = np.concatenate(ys, 0)
        tstar = optimal_thresholds(P, Y, beta=2.0)
        for k in range(K):
            if Y[:, k].sum() == 0:
                continue
            p05 = P[:, k] >= 0.5
            rec05 = (p05 & (Y[:, k] == 1)).sum() / max(1, (Y[:, k] == 1).sum())
            ps_ = P[:, k] >= tstar[k]
            prec_s = (ps_ & (Y[:, k] == 1)).sum() / max(1, ps_.sum())
            if rec05 < 0.5 and prec_s >= 0.5 and tstar[k] < 0.5:
                thr[k] = float(tstar[k])   # under-detected at 0.5 AND custom stays precise
    _THRESH[feat] = thr
    return thr


def _default_feat() -> Optional[str]:
    dirs = [d for d in glob.glob(os.path.join(FEATURES_DIR, "*")) if os.path.isdir(d)]
    dirs = [os.path.basename(d) for d in dirs if glob.glob(os.path.join(d, "*.npz"))]
    if not dirs:
        return None
    # prefer: stable (ensemble+smooth) > per-class ensemble > MS-TCN > transformer > any SEQ > newest
    for pref in ("SEQ_ensemble_smooth", "SEQ_ensemble", "SEQ_r2plus1d_versatile_mstcn", "SEQ_r2plus1d_versatile"):
        if pref in dirs:
            return pref
    seqs = [d for d in dirs if d.startswith("SEQ_")]
    return sorted(seqs)[-1] if seqs else sorted(dirs)[-1]


def _video_path(key: str) -> Optional[str]:
    for root in DATA_ROOTS:
        d = os.path.join(root, key)
        if not os.path.isdir(d):
            continue
        for ext in (".mp4", ".avi"):
            p = os.path.join(d, key + ext)
            if os.path.isfile(p):
                return p
        cands = glob.glob(os.path.join(d, "*.mp4")) + glob.glob(os.path.join(d, "*.avi"))
        if cands:
            return cands[0]
    return None


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(HERE, "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.get("/api/classes")
def classes():
    return {"classes": CLASS_NAMES, "colors": PALETTE[:len(CLASS_NAMES)]}


@app.get("/api/videos")
def videos(feat: Optional[str] = None):
    feat = feat or _default_feat()
    out = []
    if feat:
        for f in sorted(glob.glob(os.path.join(FEATURES_DIR, feat, "*.npz"))):
            key = os.path.basename(f)[:-4]
            if key.startswith("_"):
                continue
            try:
                sp = str(np.load(f, allow_pickle=True)["split"])
            except Exception:
                sp = "?"
            out.append({"key": key, "split": sp, "has_video": _video_path(key) is not None})
    feats = [os.path.basename(d) for d in glob.glob(os.path.join(FEATURES_DIR, "*")) if os.path.isdir(d)]
    return {"feat": feat, "feats": sorted(feats), "videos": out}


@app.get("/api/ethogram/{key}")
def ethogram(key: str, feat: Optional[str] = None):
    feat = feat or _default_feat()
    fpath = os.path.join(FEATURES_DIR, feat, f"{key}.npz")
    if not os.path.isfile(fpath):
        return JSONResponse({"error": "no features for this video"}, status_code=404)
    d = np.load(fpath, allow_pickle=True)
    logits = d["logits"].astype(np.float32)           # (T, K)
    labels = (d["labels"] > 0).astype(np.int8)        # (T, K)
    prob = 1.0 / (1.0 + np.exp(-logits))              # sigmoid
    # per-class uncertainty (head disagreement) if the cache carries it (SEQ_ensemble_smooth)
    unc = None
    if "uncertainty" in getattr(d, "files", []):
        unc = np.round(d["uncertainty"].astype(np.float32), 3)   # (T, K)
    fps = 30.0
    vp = _video_path(key)
    if vp:
        try:
            import cv2
            cap = cv2.VideoCapture(vp); fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0; cap.release()
        except Exception:
            pass
    return {
        "key": key, "classes": CLASS_NAMES, "colors": PALETTE[:len(CLASS_NAMES)],
        "stride": EXTRACT_STRIDE, "fps": fps, "n": int(prob.shape[0]),
        "prob": np.round(prob, 3).T.tolist(),          # K x T
        "gt": labels.T.tolist(),                        # K x T
        "unc": unc.T.tolist() if unc is not None else None,   # K x T uncertainty (or null)
        "thresholds": [round(float(t), 3) for t in _val_thresholds(feat)],   # per-class, F1-optimal on val
    }


@app.post("/api/save_labels")
async def save_labels(request: Request):
    """Write human annotations (K x N bins, values -1/0/1) as a DeepEthogram <key>_labels.csv at full
    frame resolution, next to the video. Backs up any existing labels CSV first (never lose ground truth).
    -1 = unlabeled (ignored in training/eval); background auto-set to 1 where no behaviour is active."""
    body = await request.json()
    key = body.get("key"); rows = body.get("labels")
    stride = int(body.get("stride", EXTRACT_STRIDE))
    if not key or not rows:
        return JSONResponse({"error": "missing key/labels"}, status_code=400)
    vp = _video_path(key)
    if not vp:
        return JSONResponse({"error": "video not found"}, status_code=404)
    try:
        import cv2
        cap = cv2.VideoCapture(vp); nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0; cap.release()
    except Exception:
        nframes = 0
    K = len(CLASS_NAMES); N = len(rows[0]) if rows and rows[0] else 0
    if nframes <= 0:
        nframes = N * stride
    arr = np.zeros((nframes, K), dtype=int)
    for k in range(min(K, len(rows))):
        r = rows[k]
        for i, v in enumerate(r):
            f0 = i * stride; f1 = min(nframes, f0 + stride)
            if f1 > f0:
                arr[f0:f1, k] = int(v)
    beh = arr[:, 1:]
    unl = (beh == -1).any(axis=1)                       # any unlabeled behaviour -> row unlabeled
    bg = (beh <= 0).all(axis=1) & (beh >= 0).all(axis=1)  # no behaviour active & nothing unlabeled
    arr[:, 0] = np.where(bg, 1, 0)
    arr[unl, 0] = -1
    folder = os.path.dirname(vp)
    out = os.path.join(folder, f"{key}_labels.csv")
    if os.path.isfile(out):
        try:
            shutil.copy2(out, os.path.join(folder, f"{key}_labels.bak-{time.strftime('%Y%m%d-%H%M%S')}.csv"))
        except Exception:
            pass
    pd.DataFrame(arr, columns=CLASS_NAMES).to_csv(out, index=True)
    n_annot = int((arr[:, 1:] != 0).any(axis=1).sum())
    return {"saved": out, "frames": nframes, "annotated_frames": n_annot}


@app.get("/video/{key}")
def video(key: str, request: Request):
    path = _video_path(key)
    if not path:
        return JSONResponse({"error": "video not found"}, status_code=404)
    size = os.path.getsize(path)
    range_h = request.headers.get("range")
    if range_h:
        m = re.match(r"bytes=(\d+)-(\d*)", range_h)
        start = int(m.group(1)); end = int(m.group(2)) if m.group(2) else size - 1
        end = min(end, size - 1); length = end - start + 1

        def it():
            with open(path, "rb") as f:
                f.seek(start); remaining = length
                while remaining > 0:
                    chunk = f.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk); yield chunk
        headers = {"Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes",
                   "Content-Length": str(length), "Content-Type": "video/mp4"}
        return StreamingResponse(it(), status_code=206, headers=headers)
    return StreamingResponse(open(path, "rb"), media_type="video/mp4",
                             headers={"Content-Length": str(size), "Accept-Ranges": "bytes"})


@app.get("/api/leaderboard")
def leaderboard():
    if not os.path.isfile(DB):
        return {"runs": []}
    c = sqlite3.connect(DB)
    try:
        rows = c.execute("SELECT run_id, backbone, map_mean_nobg, f1_valthresh_mean_nobg, per_class_map, ts "
                         "FROM runs ORDER BY map_mean_nobg DESC").fetchall()
    except sqlite3.OperationalError:
        return {"runs": []}
    def clean(x):  # NaN/Inf -> None (JSON-compliant)
        if isinstance(x, float):
            return x if np.isfinite(x) else None
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        return x
    runs = [{"run_id": r[0], "model": r[1], "mAP": clean(r[2]), "f1": clean(r[3]),
             "per_class": clean(json.loads(r[4])) if r[4] else {}, "ts": r[5]} for r in rows]
    return {"runs": runs, "classes": CLASS_NAMES}


def _launch(job_id: str, cmd: list):
    log = os.path.join(PKG_ROOT, "results", f"job_{job_id}.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    f = open(log, "w")
    proc = subprocess.Popen(cmd, cwd=PKG_ROOT, stdout=f, stderr=subprocess.STDOUT,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"})
    _JOBS[job_id] = {"cmd": " ".join(cmd), "log": log, "proc": proc, "started": time.time()}


@app.post("/api/infer")
async def infer(request: Request):
    body = await request.json()
    ckpt = body.get("ckpt", "results/checkpoints/clip3d_versatile/best_versatile.ckpt")
    out_name = body.get("out_name", "gui_infer")
    job_id = f"infer_{time.strftime('%H%M%S')}"
    _launch(job_id, [sys.executable, "-m", "behavior_trainer.extract_features",
                     "model=clip3d_r2plus1d", "augmentation=versatile", "resume=false",
                     f"ckpt_path={ckpt}", f"out_name={out_name}",
                     "trainer.batch_size=8", "trainer.num_workers=4"])
    return {"job_id": job_id}


@app.post("/api/train")
async def train(request: Request):
    body = await request.json()
    model = body.get("model", "clip3d_r2plus1d")
    aug = body.get("augmentation", "versatile")
    run_name = body.get("run_name", f"gui_{model}")
    epochs = int(body.get("max_epochs", 20))
    job_id = f"train_{time.strftime('%H%M%S')}"
    _launch(job_id, [sys.executable, "-m", "behavior_trainer.train",
                     f"model={model}", f"augmentation={aug}", f"run_name={run_name}",
                     f"trainer.max_epochs={epochs}", "trainer.batch_size=4",
                     "data.samples_per_epoch=12000", "data.eval_stride=25", "data.test_stride=4",
                     "trainer.num_workers=4", "trainer.precision=16-mixed"])
    return {"job_id": job_id}


@app.get("/api/jobs")
def jobs():
    out = []
    for jid, j in _JOBS.items():
        rc = j["proc"].poll()
        status = "running" if rc is None else ("done" if rc == 0 else f"failed({rc})")
        tail = ""
        try:
            with open(j["log"], encoding="utf-8", errors="ignore") as f:
                tail = f.read().replace("\r", "\n").splitlines()[-1:]
                tail = tail[0] if tail else ""
        except Exception:
            pass
        out.append({"job_id": jid, "status": status, "cmd": j["cmd"],
                    "elapsed": int(time.time() - j["started"]), "tail": tail[:200]})
    return {"jobs": out[::-1]}


def main():
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
