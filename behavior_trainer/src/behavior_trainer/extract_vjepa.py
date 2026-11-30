"""Frozen V-JEPA 2 (video foundation model) features -> per-frame feature cache for the temporal head.

    USE_TF=0 python -m behavior_trainer.extract_vjepa --out-name vjepa2l_256
    USE_TF=0 python -m behavior_trainer.extract_vjepa --data heldout --out-name vjepa2l_256_heldout
    python -m behavior_trainer.train_temporal --config-name config_temporal feat_name=vjepa2l_256

One clip every --clip-stride frames (centre c): --frames frames at step --frame-step around c
(default 16 frames x step 2 = ~1.07 s at 30 fps), whole frame squashed to --res x --res (as the
champion sees it), ImageNet-normalised. Feature per clip (2 x 1024 for ViT-L):
    [mean of all tokens, mean of the 2 central temporal token slices]
The cache uses the SAME grid as the other caches (one row per --stride frames, labels at those
frames); with clip-stride = 2 x stride each clip feature is repeated on the 2 nearest rows.

Output: results/features/<out_name>/<key>.npz with logits=(T, D) float16, labels, split.
Resumable: existing files are skipped. Needs transformers 4.53-4.57 with torch 2.5 (USE_TF=0
avoids the broken TensorFlow of the base Anaconda being imported).
"""

import argparse
import os
import time
from typing import Dict

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .data.dataset import discover_records, load_split
from .extract_foundation import PKG_ROOT, read_labels

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def iter_clips(path: str, n: int, clip_stride: int, frames: int, step: int, res: int):
    """Yield (clip_idx, uint8 (frames, res, res, 3)) for centres c = 0, clip_stride, ... < n.

    Frames c + step*k, k in [-frames/2, frames/2), clamped to [0, n-1]. Sequential decode; only the
    frames some clip needs are converted/resized; unreadable frames replicate the last good one.
    """
    import cv2
    half = frames // 2
    offsets = [step * k for k in range(-half, frames - half)]
    centres = list(range(0, n, clip_stride))
    needed = set()
    for c in centres:
        for o in offsets:
            needed.add(min(max(c + o, 0), n - 1))
    cap = cv2.VideoCapture(path)
    n_declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    buf: Dict[int, np.ndarray] = {}
    last = np.zeros((res, res, 3), np.uint8)
    pos, ci = 0, 0
    try:
        while ci < len(centres):
            # decode until the last frame the next clip needs is available
            target = min(centres[ci] + offsets[-1], n - 1)
            while pos <= target:
                if pos in needed:
                    ok, fr = cap.read()
                    if ok and fr is not None:
                        last = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (res, res), interpolation=cv2.INTER_AREA)
                    elif pos + 1 < n_declared:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, pos + 1)
                    buf[pos] = last
                else:
                    if not cap.grab() and pos + 1 < n_declared:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, pos + 1)
                pos += 1
            c = centres[ci]
            idx = [min(max(c + o, 0), n - 1) for o in offsets]
            yield ci, np.stack([buf[i] for i in idx])
            ci += 1
            if ci < len(centres):                          # drop frames no later clip needs
                lo = max(centres[ci] + offsets[0], 0)
                for k in [k for k in buf if k < lo]:
                    del buf[k]
    finally:
        cap.release()


class Clips(IterableDataset):
    def __init__(self, jobs, clip_stride, frames, step, res):
        self.jobs, self.args = jobs, (clip_stride, frames, step, res)

    def __iter__(self):
        wi = get_worker_info()
        mine = self.jobs if wi is None else self.jobs[wi.id::wi.num_workers]
        for jid, path, n in mine:
            for ci, clip in iter_clips(path, n, *self.args):
                yield jid, ci, torch.from_numpy(clip)


def build_model(name: str, device):
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass
    from transformers import VJEPA2Model
    m = VJEPA2Model.from_pretrained(name, dtype=torch.float16, attn_implementation="sdpa")
    return m.eval().to(device)


@torch.no_grad()
def embed(model, x_uint8: torch.Tensor, mean, std, tubelet: int = 2) -> torch.Tensor:
    """x (B, T, H, W, 3) uint8 -> (B, 2*D)."""
    x = x_uint8.permute(0, 1, 4, 2, 3).float().div_(255.0)          # B,T,C,H,W
    x = ((x - mean) / std).half()
    tok = model.get_vision_features(x)                               # (B, T/tubelet * h * w, D)
    B, N, D = tok.shape
    tt = x.shape[1] // tubelet
    tok = tok.view(B, tt, N // tt, D)
    central = tok[:, tt // 2 - 1: tt // 2 + 1].mean((1, 2))
    return torch.cat([tok.mean((1, 2)), central], 1).float()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="facebook/vjepa2-vitl-fpc64-256")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--frame-step", type=int, default=2)
    ap.add_argument("--data", default="maternal")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--stride", type=int, default=4, help="row grid of the cache (as the other caches)")
    ap.add_argument("--clip-stride", type=int, default=8, help="one clip every N frames (multiple of --stride)")
    ap.add_argument("--out-name", required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    assert a.clip_stride % a.stride == 0
    rep = a.clip_stride // a.stride

    from omegaconf import OmegaConf
    dcfg = OmegaConf.load(os.path.join(PKG_ROOT, "configs", "data", f"{a.data}.yaml"))
    class_names = list(dcfg.class_names)
    records = discover_records(dcfg.data_path)
    split = load_split(dcfg.split_file)
    out_dir = os.path.join(PKG_ROOT, "results", "features", a.out_name)
    os.makedirs(out_dir, exist_ok=True)

    todo, splits = [], {}
    for sp in a.splits.split(","):
        for key in split[sp]:
            if key in records and not os.path.isfile(os.path.join(out_dir, f"{key}.npz")):
                todo.append(key); splits[key] = sp
    if a.limit:
        todo = todo[:a.limit]
    labels = {k: read_labels(records[k]["label"], class_names) for k in todo}
    jobs = [(i, records[k]["rgb"], len(labels[k])) for i, k in enumerate(todo)]
    need = {jid: len(range(0, n, a.clip_stride)) for jid, _, n in jobs}
    total = sum(need.values())
    print(f"[vjepa] {a.model} {a.frames}x{a.frame_step} @ {a.res}px  {len(todo)} videos, {total} clips -> {out_dir}", flush=True)
    if not todo:
        return

    device = torch.device("cuda")
    model = build_model(a.model, device)
    mean = torch.tensor(MEAN, device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 1, 3, 1, 1)
    dim = 2 * model.config.hidden_size
    feats: Dict[int, np.ndarray] = {}
    filled: Dict[int, int] = {}

    loader = DataLoader(Clips(jobs, a.clip_stride, a.frames, a.frame_step, a.res), batch_size=a.batch_size,
                        num_workers=a.workers, pin_memory=True, prefetch_factor=4)
    t0, done_clips, done_videos, last_report = time.time(), 0, 0, 0
    for jid, ci, x in loader:
        f = embed(model, x.to(device, non_blocking=True), mean, std).cpu().numpy().astype(np.float16)
        for j, i, v in zip(jid.tolist(), ci.tolist(), f):
            if j not in feats:
                feats[j] = np.zeros((need[j], dim), np.float16); filled[j] = 0
            feats[j][i] = v; filled[j] += 1
            if filled[j] == need[j]:
                key = todo[j]
                centres = np.arange(0, len(labels[key]), a.stride)
                clip_feats = feats.pop(j)
                rows = np.minimum(centres // a.clip_stride, len(clip_feats) - 1)
                # row r (frame r*stride) takes the clip whose centre is nearest at or before it;
                # with rep=2 that is rows 2i, 2i+1 -> clip i (offset of 0 / +4 frames)
                np.savez_compressed(os.path.join(out_dir, f"{key}.npz"), logits=clip_feats[rows],
                                    labels=labels[key][centres], split=splits[key])
                done_videos += 1
        done_clips += len(f)
        if done_videos - last_report >= 25:
            last_report = done_videos
            rate = done_clips / (time.time() - t0)
            print(f"[vjepa] {done_videos}/{len(todo)} videos  {rate:.1f} clips/s  "
                  f"ETA {(total - done_clips) / max(rate, 1e-6) / 60:.0f} min", flush=True)
    rate = done_clips / (time.time() - t0)
    print(f"[vjepa] done: {done_videos} videos, {done_clips} clips, {rate:.1f} clips/s, "
          f"{(time.time() - t0) / 60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
