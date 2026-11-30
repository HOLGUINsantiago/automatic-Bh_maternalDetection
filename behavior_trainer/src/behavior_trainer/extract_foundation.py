"""Frozen foundation-model features (DINOv2 & co. from timm) -> per-frame feature cache for the
temporal head. No training of the backbone: extract once, then train heads on top in minutes.

    python -m behavior_trainer.extract_foundation --out-name dinov2b_224
    python -m behavior_trainer.extract_foundation --data heldout --out-name dinov2b_224_heldout
    python -m behavior_trainer.train_temporal --config-name config_temporal feat_name=dinov2b_224

Per sampled frame (every --stride frames, same centres and labels as extract_features):
    feature = [CLS token, mean of patch tokens]  -> 2 * embed_dim  (1536 for ViT-B)
The whole frame is resized to --res x --res (as the champion sees it), ImageNet-normalised.

Output: results/features/<out_name>/<key>.npz with logits=(T, D) float16 features (the key name
is what SequenceDataset reads), labels=(T, K) int8, split. Resumable: existing files are skipped.
Decoding runs in --workers processes (one video each) feeding the GPU.
"""

import argparse
import os
import time
from typing import Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .data.dataset import discover_records, load_split

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def read_labels(csv: str, class_names) -> np.ndarray:
    """Same parsing as VideoBehaviorDataset."""
    df = pd.read_csv(csv, index_col=0)
    y = np.zeros((len(df), len(class_names)), dtype=np.int8)
    for k, c in enumerate(class_names):
        if c in df.columns:
            y[:, k] = (pd.to_numeric(df[c], errors="coerce").fillna(0).to_numpy() > 0).astype(np.int8)
    return y


def iter_sampled_frames(path: str, n: int, stride: int, res: int):
    """Yield (frame_idx, RGB uint8 (res,res,3)) for frame_idx = 0, stride, ... < n.

    Sequential decode; skipped frames are only grabbed (2-3x faster). Unreadable or missing frames
    (corrupt / video shorter than its label file) replicate the last good frame, like the training
    dataset does.
    """
    import cv2
    cap = cv2.VideoCapture(path)
    n_declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    last = np.zeros((res, res, 3), np.uint8)
    pos = 0                                   # index of the next frame the decoder will return
    try:
        for target in range(0, n, stride):
            while pos < target:               # skip frames we do not need
                if not cap.grab() and pos + 1 < n_declared:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, pos + 1)
                pos += 1
            ok, fr = cap.read()
            if not ok and pos + 1 < n_declared:
                cap.set(cv2.CAP_PROP_POS_FRAMES, pos + 1)
            pos += 1
            if ok and fr is not None:
                last = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (res, res), interpolation=cv2.INTER_AREA)
            yield target, last
    finally:
        cap.release()


class SampledFrames(IterableDataset):
    """Videos are sharded across DataLoader workers; each worker streams its videos' frames."""

    def __init__(self, jobs, stride: int, res: int):
        self.jobs, self.stride, self.res = jobs, stride, res     # jobs: list of (job_id, path, n)

    def __iter__(self):
        wi = get_worker_info()
        mine = self.jobs if wi is None else self.jobs[wi.id::wi.num_workers]
        for jid, path, n in mine:
            for fi, fr in iter_sampled_frames(path, n, self.stride, self.res):
                yield jid, fi // self.stride, torch.from_numpy(fr)


def build_backbone(name: str, res: int, device):
    import timm
    try:                                      # this network intercepts HTTPS: use the OS trust store
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass
    m = timm.create_model(name, pretrained=True, num_classes=0, img_size=res)
    cfg = m.pretrained_cfg
    mean = torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406)), device=device).view(1, 3, 1, 1)
    std = torch.tensor(cfg.get("std", (0.229, 0.224, 0.225)), device=device).view(1, 3, 1, 1)
    return m.eval().to(device).half(), mean, std


@torch.no_grad()
def embed(model, x_uint8: torch.Tensor, mean, std) -> torch.Tensor:
    x = x_uint8.permute(0, 3, 1, 2).float().div_(255.0)
    x = ((x - mean) / std).half()
    tok = model.forward_features(x)                          # (B, prefix + patches, C)
    cls = tok[:, 0]
    patches = tok[:, model.num_prefix_tokens:].mean(1)
    return torch.cat([cls, patches], 1).float()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="vit_base_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--data", default="maternal", help="data config under configs/data/ (maternal | heldout)")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--out-name", required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (quick test)")
    a = ap.parse_args()

    from omegaconf import OmegaConf
    dcfg = OmegaConf.load(os.path.join(PKG_ROOT, "configs", "data", f"{a.data}.yaml"))
    class_names = list(dcfg.class_names)
    records = discover_records(dcfg.data_path)
    split = load_split(dcfg.split_file)
    out_dir = os.path.join(PKG_ROOT, "results", "features", a.out_name)
    os.makedirs(out_dir, exist_ok=True)

    todo, labels, splits = [], {}, {}
    for sp in a.splits.split(","):
        for key in split[sp]:
            if key in records and not os.path.isfile(os.path.join(out_dir, f"{key}.npz")):
                todo.append(key); splits[key] = sp
    if a.limit:
        todo = todo[:a.limit]
    for key in todo:
        labels[key] = read_labels(records[key]["label"], class_names)
    jobs = [(i, records[k]["rgb"], len(labels[k])) for i, k in enumerate(todo)]
    total = sum(len(range(0, n, a.stride)) for _, _, n in jobs)
    print(f"[foundation] {a.model} @ {a.res}px  {len(todo)} videos, {total} frames to embed -> {out_dir}")
    if not todo:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, mean, std = build_backbone(a.model, a.res, device)
    dim = 2 * model.num_features
    feats: Dict[int, np.ndarray] = {}
    filled: Dict[int, int] = {}
    need = {jid: len(range(0, n, a.stride)) for jid, _, n in jobs}

    loader = DataLoader(SampledFrames(jobs, a.stride, a.res), batch_size=a.batch_size,
                        num_workers=a.workers, pin_memory=True, persistent_workers=False)
    t0, done_frames, done_videos, last_report = time.time(), 0, 0, 0
    for jid, idx, x in loader:
        f = embed(model, x.to(device, non_blocking=True), mean, std).cpu().numpy().astype(np.float16)
        for j, i, v in zip(jid.tolist(), idx.tolist(), f):
            if j not in feats:
                feats[j] = np.zeros((need[j], dim), np.float16); filled[j] = 0
            feats[j][i] = v; filled[j] += 1
            if filled[j] == need[j]:                         # video complete -> write and free
                key = todo[j]
                centres = np.arange(0, len(labels[key]), a.stride)
                np.savez_compressed(os.path.join(out_dir, f"{key}.npz"), logits=feats.pop(j),
                                    labels=labels[key][centres], split=splits[key])
                done_videos += 1
        done_frames += len(f)
        if done_videos - last_report >= 25:
            last_report = done_videos
            rate = done_frames / (time.time() - t0)
            print(f"[foundation] {done_videos}/{len(todo)} videos  {rate:.0f} frames/s  "
                  f"ETA {(total - done_frames) / max(rate, 1e-6) / 60:.0f} min", flush=True)
    rate = done_frames / (time.time() - t0)
    print(f"[foundation] done: {done_videos} videos, {done_frames} frames, {rate:.0f} frames/s, "
          f"{(time.time() - t0) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
