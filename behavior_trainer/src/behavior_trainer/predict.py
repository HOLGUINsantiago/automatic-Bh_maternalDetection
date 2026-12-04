"""Deployment inference: raw videos (no labels needed) -> per-frame ethograms + per-video summary.

Runs a full pipeline on any folder of videos (--engine):
  vjepa     V-JEPA 2 ViT-L fine-tuned (16x2-frame clips @256 px, one every 8 frames) -> temporal head
            (Transformer) -> per-class thresholds -> bout post-processing. Best model (test mAP 0.773,
            held-out 0.575). Needs a GPU with >= 8 GB and the DGX checkpoints (see VJEPA below).
  champion  R(2+1)D clip model (stride-4 per-frame logits) -> temporal head -> thresholds. Previous
            model (0.707 / 0.460); runs on a laptop GPU.
    -> CSVs ready for R.

    python -m behavior_trainer.predict --engine vjepa --videos /path/videos --out predictions/cohorte4

    python -m behavior_trainer.predict --videos "G:/LBN/Videos_supp_cohorte_4_1hour" --out predictions/cohorte4
    python -m behavior_trainer.predict --videos a.avi b.mp4 --out preds --thresholds auto

Two passes, so re-thresholding is cheap:
  1. per video, cache backbone + temporal logits in <out>/<video>/<video>.npz (skipped if present);
  2. pick thresholds and write the CSVs + summary.csv (re-run with another --thresholds in seconds).

Threshold modes (--thresholds):
  val    (default) thresholds fitted on the champion's VALIDATION split (results/champion_thresholds.json).
  fixed  0.5 for every class.
  auto   label-free: per-class score quantile so the predicted rate matches the TRAINING prior.
         Computed on ALL videos of this run pooled together. Never run it separately per condition
         or per video: that would force every group to the same behaviour rates and erase the very
         LBN vs CONT differences you want to measure.
  <file.json>  explicit thresholds ({"thresholds": [...]} in class order).

Outputs in --out:
  <video>/<video>_predictions.csv  one row per frame, binary 0/1 per class (DeepEthogram-like layout)
  <video>/<video>_probs.csv        one row per analysed frame (every --stride frames): probabilities
  <video>/<video>.npz              cached logits (backbone_logits, logits) for re-thresholding
  summary.csv                      per video x class: % time, bouts, mean bout duration (+ parsed
                                   condition / cage / date from the filename)
  run_info.json                    checkpoints, thresholds and settings used (provenance)

Build the thresholds file once (needs the validation cache results/features/SEQ_r2plus1d_versatile):
    python -m behavior_trainer.predict --build-thresholds SEQ_r2plus1d_versatile
"""

import argparse
import glob
import json
import os
import queue
import re
import threading
import time
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_DIR = os.path.join(PKG_ROOT, "configs")

CHAMPION = {
    "model": "clip3d_r2plus1d",
    "augmentation": "versatile",
    "backbone_ckpt": "results/checkpoints/clip3d_versatile/best_versatile.ckpt",
    "temporal_ckpt": "results/checkpoints/temporal_r2plus1d_versatile_transformer/last.ckpt",
    "temporal_kind": "transformer",
    "thresholds_file": "results/champion_thresholds.json",
    "stride": 4,   # extract_stride the temporal head was trained on -- do not change
}
# Fine-tuned V-JEPA 2 (results/compare_vjepa2l_ft_e4.md). Checkpoints live on the DGX
# (~/santiago/LBN/behavior_trainer/results/checkpoints); best.pt holds the fine-tuned blocks + head.
VJEPA = {
    "ft_ckpt": "results/checkpoints/vjepa2l_ft_e4/best.pt",
    "temporal_ckpt": "results/checkpoints/temporal_vjepa2l_ft_e4_transformer/best.ckpt",
    "temporal_kind": "transformer",
    "thresholds_file": "results/vjepa_ft_thresholds.json",
    "postprocess": "results/postprocess_vjepa2l_ft_e4_v2.json",
    "stride": 4,        # row grid of the temporal head -- do not change
    "clip_stride": 8,   # one V-JEPA clip every 8 frames (as in training export) -- do not change
}
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")

# Per-class reliability of the champion for LBN vs CONT comparisons: frame-level mAP (in-dist test /
# held-out new cages) AND condition-dependent error (results/condition_bias_report.md). See README.
RELIABILITY = {
    "Onnest": "reliable", "Offnest": "reliable (recalibrate on new cohorts)",
    "ABN": "underestimated; use with calibration",
    "Eat_drink": "BIASED by condition: overestimated in LBN (hides LBN<CONT)",
    "Selfgrooming": "underestimated in LBN (shrinks the LBN>CONT effect)",
    "Build": "BIASED by condition (under in CONT, over in LBN)",
    "Groomingpups": "NOT reliable", "Carryingpups": "do not use", "Kicking": "do not use",
}
# Same for the fine-tuned V-JEPA + bout post-processing (condition_bias_report_vjft_post.md).
RELIABILITY_VJEPA = {
    "Onnest": "reliable", "Offnest": "reliable",
    "ABN": "reliable for % time; bout durations noisy",
    "Eat_drink": "reliable in known cages; check on new cohorts",
    "Selfgrooming": "% time ok; mean bout duration underestimated in LBN",
    "Build": "% time and bout counts ok",
    "Groomingpups": "no LBN bias in known cages (self/pup grooming decoded per bout); under-detected on new cages",
    "Carryingpups": "do not use", "Kicking": "do not use",
}


def _abs(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(PKG_ROOT, p)


# --------------------------------------------------------------------------- videos
def list_videos(paths: List[str]) -> List[str]:
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                out += [os.path.join(root, f) for f in sorted(files) if f.lower().endswith(VIDEO_EXT)]
        elif os.path.isfile(p):
            out.append(p)
        else:
            print(f"[predict] WARNING: not found: {p}")
    return sorted(dict.fromkeys(out))


def iter_clips(path: str, num_images: int, stride: int, resize: int,
               stats: Optional[dict] = None) -> Iterator[Tuple[int, np.ndarray]]:
    """Decode the video ONCE, sequentially, and yield (centre_frame, clip) for centres 0, stride, ...

    The clip is ``num_images`` consecutive RGB frames centred on the frame, edge frames replicated:
    exactly what VideoBehaviorDataset feeds the model in training, but without per-sample seeking
    (orders of magnitude faster on 1-hour videos). Clip layout: (num_images*3, H, W) float32 in [0,1].

    Corrupt frames (seen in raw MJPG .avi: after one bad frame, sequential reads fail forever) are
    handled like the training dataset does: seek to the next frame and replicate the last good frame
    for the unreadable one, so frame indices stay aligned with real time.
    ``stats`` receives n_frames and n_filled (frames replaced by the previous good one).
    """
    import cv2
    half = num_images // 2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    n_declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: Dict[int, np.ndarray] = {}

    def clip(c: int, last: int) -> np.ndarray:
        idxs = [min(max(c + o, 0), last) for o in range(-half, half + 1)]
        x = np.stack([frames[i] for i in idxs], 0).astype(np.float32) / 255.0      # (T,H,W,3)
        return x.transpose(0, 3, 1, 2).reshape(-1, resize, resize)                 # (T*3,H,W)

    j, c, filled, last_good = -1, 0, 0, None
    try:
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                if j + 1 >= n_declared:                # genuine end of video
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, j + 2)   # skip the unreadable frame j+1
                fr, filled = None, filled + 1
            j += 1
            if fr is None:   # unreadable: previous good frame (black if none yet)
                fr = last_good if last_good is not None else np.zeros((resize, resize, 3), np.uint8)
            else:
                fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                if fr.shape[0] != resize or fr.shape[1] != resize:
                    fr = cv2.resize(fr, (resize, resize))
                last_good = fr
            frames[j] = fr
            while c + half <= j:                       # full window available
                yield c, clip(c, j)
                c += stride
            for k in [k for k in frames if k < c - half]:
                del frames[k]
    finally:
        cap.release()
        if stats is not None:
            stats["n_frames"] = j + 1
            stats["n_filled"] = filled
    while j >= 0 and c <= j:                           # tail: replicate the last frame
        yield c, clip(c, j)
        c += stride


def video_meta(path: str) -> Tuple[float, int]:
    import cv2
    cap = cv2.VideoCapture(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return fps, n


def parse_name(stem: str) -> Dict[str, str]:
    """Best-effort metadata from names like 'C4-Cage2-CONT-2025-12-06_21-51-05' or 'Cage8-LBN-...'."""
    cond = re.search(r"(?<![A-Za-z])(CONT|LBN)(?![A-Za-z])", stem, re.I)
    cage = re.search(r"Cage\s*([A-Za-z0-9]+)", stem, re.I)
    coh = re.match(r"C(\d+)-", stem)
    dt = re.search(r"(\d{4}-\d{2}-\d{2})[_ ](\d{2}-\d{2}-\d{2})", stem)
    return {
        "condition": cond.group(1).upper() if cond else "",
        "cage": cage.group(1) if cage else "",
        "cohort": coh.group(1) if coh else "",
        "date": dt.group(1) if dt else "",
        "time": dt.group(2).replace("-", ":") if dt else "",
    }


# --------------------------------------------------------------------------- models
def load_backbone(model_name: str, augmentation: str, ckpt: str, device):
    """Build the backbone exactly as in training (Hydra config) and load its checkpoint."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from .lightning_module import BehaviorLitModule
    from .models.two_stream import build_two_stream

    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(config_name="config", overrides=[f"model={model_name}", f"augmentation={augmentation}"])
    class_names = list(cfg.data.class_names)
    num_images = cfg.data.num_flows + 1
    if "streams" in cfg.model:
        from .models.multistream import build_multistream
        model = build_multistream(
            streams=OmegaConf.to_container(cfg.model.streams, resolve=True), num_classes=len(class_names),
            num_flows=cfg.data.num_flows, flow_generator_name=cfg.data.flow_generator,
            flow_checkpoint=cfg.data.flow_checkpoint, flow_div=cfg.data.flow_div,
            pretrained=False, drop_rate=cfg.model.get("drop_rate", 0.25))
    else:
        model = build_two_stream(
            backbone=cfg.model.backbone, num_classes=len(class_names), num_flows=cfg.data.num_flows,
            flow_generator_name=cfg.data.flow_generator, flow_checkpoint=cfg.data.flow_checkpoint,
            flow_div=cfg.data.flow_div, pretrained=False, drop_rate=cfg.model.drop_rate,
            flow_weight=cfg.model.flow_weight)
    lit = BehaviorLitModule(model=model, class_names=class_names, num_images=num_images, pos_weight=None,
                            aug_cfg=cfg.augmentation, mean=cfg.data.normalization.mean,
                            std=cfg.data.normalization.std)
    state = torch.load(ckpt, map_location="cpu")["state_dict"]
    missing, _ = lit.load_state_dict(state, strict=False)
    missing = [k for k in missing if k.startswith("model.") and "flow_generator" not in k]
    if missing:
        raise RuntimeError(f"checkpoint {ckpt} does not match model {model_name}: missing {missing[:5]}...")
    lit.eval().to(device)
    aug = lit._aug_eval.to(device)
    return lit, aug, class_names, num_images, int(cfg.data.resize)


@torch.no_grad()
def backbone_logits(lit, aug, path: str, num_images: int, stride: int, resize: int,
                    batch_size: int, device, amp: bool = False) -> Tuple[np.ndarray, int]:
    """(T, K) logits at centres 0, stride, 2*stride, ... and the number of decoded frames.
    Decoding runs in a thread to overlap the GPU."""
    stats: dict = {}
    q: "queue.Queue" = queue.Queue(maxsize=4 * batch_size)
    err: List[BaseException] = []

    def producer():
        try:
            for item in iter_clips(path, num_images, stride, resize, stats):
                q.put(item)
        except BaseException as e:      # surface decode errors in the main thread
            err.append(e)
        finally:
            q.put(None)

    threading.Thread(target=producer, daemon=True).start()
    outs, batch = [], []

    def flush():
        x = torch.from_numpy(np.stack(batch, 0)).to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            outs.append(lit.model(aug(x, num_images)).float().cpu().numpy())
        batch.clear()

    while True:
        item = q.get()
        if item is None:
            break
        batch.append(item[1])
        if len(batch) == batch_size:
            flush()
    if batch:
        flush()
    if err:
        raise err[0]
    logits = np.concatenate(outs, 0) if outs else np.zeros((0, 0), np.float32)
    if stats.get("n_filled"):
        print(f"[predict]   {stats['n_filled']} unreadable frame(s) replaced by the previous good frame")
    return logits, int(stats.get("n_frames", 0))


def load_vjepa(ft_ckpt: str, device):
    from .finetune_vjepa import VJEPAClassifier
    ck = torch.load(ft_ckpt, map_location="cpu", weights_only=False)
    targs = ck["args"]
    model = VJEPAClassifier(targs["model"], len(ck["class_names"]), targs["unfreeze"], grad_ckpt=False)
    missing = set(ck["state"]) - set(model.state_dict())
    if missing:
        raise SystemExit(f"[predict] {ft_ckpt}: unknown keys {sorted(missing)[:5]}")
    model.load_state_dict(ck["state"], strict=False)
    return model.to(device).eval(), list(ck["class_names"]), targs


@torch.no_grad()
def vjepa_features(model, path: str, n: int, stride: int, clip_stride: int, frames: int, batch_size: int,
                   device) -> np.ndarray:
    """(T, D+K) [pooled embedding, clip logits] on the row grid 0, stride, ... < n (as finetune_vjepa export)."""
    from .extract_vjepa import iter_clips as vj_clips
    from .finetune_vjepa import prep
    q: "queue.Queue" = queue.Queue(maxsize=4 * batch_size)
    err: List[BaseException] = []

    import cv2

    def jpeg_roundtrip(clip):
        # the model was fine-tuned / evaluated on JPEG-q90 frames (frame_cache): show it the same
        out = np.empty_like(clip)
        for i, fr in enumerate(clip):
            enc = cv2.imencode(".jpg", fr[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
            out[i] = cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1]
        return out

    def producer():
        try:
            for ci, clip in vj_clips(path, n, clip_stride, frames, 2, 256):
                q.put((ci, jpeg_roundtrip(clip)))
        except BaseException as e:
            err.append(e)
        finally:
            q.put(None)

    threading.Thread(target=producer, daemon=True).start()
    outs, batch = [], []

    def flush():
        x = torch.from_numpy(np.stack(batch, 0))
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, emb = model(prep(x, device, False))
        outs.append(torch.cat([emb.float(), logits.float()], 1).cpu().numpy())
        batch.clear()

    while True:
        item = q.get()
        if item is None:
            break
        batch.append(item[1])
        if len(batch) == batch_size:
            flush()
    if batch:
        flush()
    if err:
        raise err[0]
    F = np.concatenate(outs, 0).astype(np.float16).astype(np.float32)   # same precision as the training cache
    rows = np.minimum(np.arange(0, n, stride) // clip_stride, len(F) - 1)
    return F[rows]


# --------------------------------------------------------------------------- thresholds
def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def build_thresholds_file(feat: str, out_file: str, class_names: List[str]):
    """Val thresholds + train priors from a SEQ cache (results/features/<feat>), saved as JSON so
    deployment (e.g. on a cluster without the caches) does not need the training data."""
    from .metrics import conservative_val_thresholds
    P = {"train": [], "val": []}
    Y = {"train": [], "val": []}
    for f in glob.glob(os.path.join(PKG_ROOT, "results", "features", feat, "*.npz")):
        if os.path.basename(f).startswith("_"):
            continue
        d = np.load(f, allow_pickle=True)
        sp = str(d["split"])
        if sp in P:
            P[sp].append(sigmoid(d["logits"].astype(np.float32)))
            Y[sp].append((d["labels"] > 0).astype(np.int8))
    if not P["val"] or not Y["train"]:
        raise SystemExit(f"[predict] no train/val videos in results/features/{feat}")
    thr = conservative_val_thresholds(np.concatenate(P["val"]), np.concatenate(Y["val"]))
    priors = np.concatenate(Y["train"]).mean(0)
    info = {"source_feat": feat, "class_names": class_names,
            "val_thresholds": [round(float(t), 4) for t in thr],
            "train_priors": [round(float(p), 6) for p in priors],
            "created": time.strftime("%Y-%m-%d %H:%M")}
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))
    print(f"[predict] thresholds -> {out_file}")


def pick_thresholds(mode: str, probs_all: List[np.ndarray], thr_file: str, K: int) -> Tuple[np.ndarray, str]:
    if mode == "fixed":
        return np.full(K, 0.5), "fixed 0.5"
    if mode in ("val", "auto"):
        if not os.path.isfile(thr_file):
            raise SystemExit(f"[predict] missing {thr_file}. Build it with --build-thresholds "
                             "SEQ_r2plus1d_versatile, or use --thresholds fixed.")
        info = json.load(open(thr_file, encoding="utf-8"))
        if mode == "val":
            return np.asarray(info["val_thresholds"], dtype=np.float64), f"val ({info['source_feat']})"
        from .auto_calibrate import auto_thresholds
        P = np.concatenate(probs_all, 0)
        return auto_thresholds(P, np.asarray(info["train_priors"])), \
            f"auto (pooled over {len(probs_all)} videos, priors of {info['source_feat']})"
    info = json.load(open(mode, encoding="utf-8"))
    return np.asarray(info["thresholds"], dtype=np.float64), f"file {mode}"


# --------------------------------------------------------------------------- outputs
def bouts(b: np.ndarray) -> np.ndarray:
    """Lengths (in frames) of runs of 1s."""
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def write_outputs(stem: str, vdir: str, probs: np.ndarray, thr: np.ndarray, class_names: List[str],
                  stride: int, fps: float, n_frames: int, post=None, reliability=None) -> List[dict]:
    centres = np.arange(probs.shape[0]) * stride
    pd.DataFrame(probs, columns=class_names).assign(frame=centres, time_s=np.round(centres / fps, 3)) \
        .set_index("frame").to_csv(os.path.join(vdir, f"{stem}_probs.csv"), float_format="%.4f")

    # every frame f takes the decision of centre (f // stride) -- same convention as the GUI
    n = max(n_frames, int(centres[-1]) + 1) if len(centres) else n_frames
    idx = np.minimum(np.arange(n) // stride, probs.shape[0] - 1)
    if post:                                   # bout post-processing runs on the row grid
        from .postprocess import apply as apply_post
        binary = apply_post(probs, thr, post)[idx]
    else:
        binary = (probs[idx] >= thr.reshape(1, -1)).astype(np.int8)
    pd.DataFrame(binary, columns=class_names).to_csv(os.path.join(vdir, f"{stem}_predictions.csv"))

    rows, meta = [], parse_name(stem)
    for k, c in enumerate(class_names):
        if c == "background":
            continue
        b = bouts(binary[:, k])
        rows.append({"video": stem, **meta, "behavior": c, "reliability": (reliability or RELIABILITY).get(c, ""),
                     "n_frames": n, "duration_s": round(n / fps, 2),
                     "pct_time": round(100.0 * binary[:, k].mean(), 3) if n else 0.0,
                     "n_bouts": int(len(b)),
                     "mean_bout_s": round(float(b.mean()) / fps, 3) if len(b) else 0.0,
                     "threshold": round(float(thr[k]), 4)})
    return rows


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", help="video files and/or folders (searched recursively)")
    ap.add_argument("--out", help="output folder")
    ap.add_argument("--engine", default="champion", choices=["champion", "vjepa"],
                    help="vjepa = fine-tuned V-JEPA 2 (best; GPU >= 8 GB), champion = previous R(2+1)D model")
    ap.add_argument("--thresholds", default="val", help="val | fixed | auto | path/to/thresholds.json")
    ap.add_argument("--postprocess", default=None,
                    help="bout post-processing JSON; default: the engine's (vjepa) / none (champion); 'none' disables")
    ap.add_argument("--vjepa-ckpt", default=VJEPA["ft_ckpt"])
    ap.add_argument("--model", default=CHAMPION["model"])
    ap.add_argument("--augmentation", default=CHAMPION["augmentation"])
    ap.add_argument("--backbone-ckpt", default=CHAMPION["backbone_ckpt"])
    ap.add_argument("--temporal-ckpt", default=None, help="default: the engine's")
    ap.add_argument("--temporal-kind", default="transformer", choices=["transformer", "mstcn"])
    ap.add_argument("--thresholds-file", default=None, help="default: the engine's")
    ap.add_argument("--stride", type=int, default=CHAMPION["stride"],
                    help="analyse every Nth frame (must match the temporal head's training stride: 4)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--amp", action="store_true", help="mixed precision on GPU (faster, tiny numeric drift)")
    ap.add_argument("--overwrite", action="store_true", help="recompute cached logits")
    ap.add_argument("--build-thresholds", metavar="SEQ_FEAT",
                    help="build --thresholds-file from results/features/<SEQ_FEAT> and exit")
    a = ap.parse_args()
    E = VJEPA if a.engine == "vjepa" else CHAMPION
    a.temporal_ckpt = a.temporal_ckpt or E["temporal_ckpt"]
    a.thresholds_file = a.thresholds_file or E["thresholds_file"]
    if a.postprocess is None:
        a.postprocess = E.get("postprocess")
    if a.postprocess == "none":
        a.postprocess = None
    if a.engine == "vjepa":
        a.stride = VJEPA["stride"]

    thr_file = _abs(a.thresholds_file)
    if a.build_thresholds:
        from omegaconf import OmegaConf
        names = list(OmegaConf.load(os.path.join(CONFIG_DIR, "data", "maternal.yaml")).class_names)
        build_thresholds_file(a.build_thresholds, thr_file, names)
        return
    if not a.videos or not a.out:
        ap.error("--videos and --out are required")

    videos = list_videos(a.videos)
    if not videos:
        raise SystemExit("[predict] no videos found")
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[predict] {len(videos)} videos -> {a.out}  (device={device})")

    # ---- pass 1: logits per video (cached) ----
    lit = head = None
    from .apply_temporal import load_temporal_head, run_temporal_head
    stems, cache = [], {}
    for i, path in enumerate(videos):
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem in cache:
            print(f"[predict] WARNING: duplicate video name {stem}, skipping {path}")
            continue
        vdir = os.path.join(a.out, stem)
        os.makedirs(vdir, exist_ok=True)
        npz = os.path.join(vdir, f"{stem}.npz")
        stems.append(stem)
        cache[stem] = npz
        if os.path.isfile(npz) and not a.overwrite:
            print(f"[predict] {i+1}/{len(videos)} {stem}: cached")
            continue
        t0 = time.time()
        if a.engine == "vjepa":
            if lit is None:
                lit, class_names, targs = load_vjepa(_abs(a.vjepa_ckpt), device)
            fps, n_frames = video_meta(path)
            if n_frames <= 0:
                print(f"[predict] WARNING: unknown frame count, skipping {path}")
                stems.pop(); cache.pop(stem)
                continue
            bl = vjepa_features(lit, path, n_frames, a.stride, VJEPA["clip_stride"], targs["frames"],
                                a.batch_size, device)
        else:
            if lit is None:
                lit, aug, class_names, num_images, resize = load_backbone(
                    a.model, a.augmentation, _abs(a.backbone_ckpt), device)
            fps, _ = video_meta(path)
            bl, n_frames = backbone_logits(lit, aug, path, num_images, a.stride, resize, a.batch_size, device, a.amp)
        if bl.shape[0] == 0:
            print(f"[predict] WARNING: no frames decoded from {path}")
            stems.pop(); cache.pop(stem)
            continue
        if head is None:
            head = load_temporal_head(_abs(a.temporal_ckpt), a.temporal_kind, bl.shape[1], len(class_names), device)
        x = torch.from_numpy(bl).unsqueeze(0).to(device)
        seq = run_temporal_head(head, x).squeeze(0).transpose(0, 1).cpu().numpy()
        stage1 = bl[:, -len(class_names):] if a.engine == "vjepa" else bl     # clip logits only (not embeddings)
        np.savez_compressed(npz, backbone_logits=stage1.astype(np.float32), logits=seq.astype(np.float32),
                            stride=a.stride, fps=fps, n_frames=n_frames, source=path,
                            class_names=np.array(class_names))
        print(f"[predict] {i+1}/{len(videos)} {stem}: {bl.shape[0]} steps, {time.time()-t0:.0f}s")

    # ---- pass 2: thresholds + CSVs ----
    data = {s: np.load(cache[s], allow_pickle=True) for s in stems}
    if not data:
        raise SystemExit("[predict] nothing to write")
    class_names = [str(c) for c in next(iter(data.values()))["class_names"]]
    probs = {s: sigmoid(d["logits"].astype(np.float32)) for s, d in data.items()}
    thr, thr_desc = pick_thresholds(a.thresholds, list(probs.values()), thr_file, len(class_names))
    print(f"[predict] thresholds: {thr_desc}")
    print("           " + ", ".join(f"{c}={t:.2f}" for c, t in zip(class_names, thr)))

    post = None
    if a.postprocess:
        from .postprocess import load_params
        post = load_params(_abs(a.postprocess), class_names)
        print(f"[predict] bout post-processing: {a.postprocess} ({len([k for k in post if k != 'groups'])} classes, "
              f"{len(post.get('groups', []))} exclusive group(s))")
    reliability = RELIABILITY_VJEPA if a.engine == "vjepa" else RELIABILITY
    rows = []
    for s, d in data.items():
        rows += write_outputs(s, os.path.join(a.out, s), probs[s], thr, class_names,
                              int(d["stride"]), float(d["fps"]), int(d["n_frames"]), post, reliability)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "summary.csv"), index=False)
    with open(os.path.join(a.out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump({"date": time.strftime("%Y-%m-%d %H:%M"), "videos": len(data), "engine": a.engine,
                   "model": a.model if a.engine == "champion" else "vjepa2-vitl-fpc64-256 fine-tuned",
                   "augmentation": a.augmentation if a.engine == "champion" else None,
                   "backbone_ckpt": a.backbone_ckpt if a.engine == "champion" else a.vjepa_ckpt,
                   "temporal_ckpt": a.temporal_ckpt, "postprocess": a.postprocess,
                   "temporal_kind": a.temporal_kind, "stride": a.stride,
                   "thresholds_mode": thr_desc,
                   "thresholds": dict(zip(class_names, [round(float(t), 4) for t in thr])),
                   "reliability": reliability}, f, indent=2)
    print(f"[predict] done -> {os.path.join(a.out, 'summary.csv')}")


if __name__ == "__main__":
    main()
