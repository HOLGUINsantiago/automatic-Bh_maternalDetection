"""Apply a trained temporal head to a cached feature source and write a NEW feature cache with the
FULL-pipeline (backbone + sequence) per-frame predictions. Lets the GUI show/compare the refined
ethogram vs the raw backbone.

    python -m behavior_trainer.apply_temporal \
        src_feat=r2plus1d_versatile out_feat=SEQ_r2plus1d_versatile \
        ckpt=results/checkpoints/temporal_r2plus1d_versatile_transformer/last.ckpt

Reads results/features/<src_feat>/*.npz (logits=backbone stage-1), runs the temporal head over each
video's logit sequence, and saves results/features/<out_feat>/*.npz with the refined logits (+ same
labels + split), same format -> appears in the GUI dropdown.
"""

import glob
import os
import sys

import numpy as np
import torch

from .models.temporal_head import build_temporal_head


# Head kwargs used when the temporal heads were trained (configs/config_temporal*.yaml defaults).
HEAD_KWARGS = {
    "transformer": dict(d_model=256, nhead=8, num_layers=4, dropout=0.2),
    "mstcn": dict(num_stages=4, num_layers=10, channels=64, dropout=0.5),
}


def load_temporal_head(ckpt_path: str, kind: str, in_dim: int, num_classes: int, device) -> torch.nn.Module:
    """Build a temporal head with its training kwargs and load the Lightning checkpoint (strict)."""
    head = build_temporal_head(kind, in_dim=in_dim, num_classes=num_classes, **HEAD_KWARGS[kind])
    state = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    state = {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}
    head.load_state_dict(state)
    return head.eval().to(device)


@torch.no_grad()
def run_temporal_head(head, x: torch.Tensor, chunk: int = 8000, ov: int = 1000) -> torch.Tensor:
    """Apply the head to x (1, T, K) -> (1, K, T). For sequences longer than the transformer's
    positional limit, process OVERLAPPING windows and average the overlaps (fixes 1-hour sessions)."""
    T = x.shape[1]
    if T <= chunk:
        return head(x)[-1]
    step = chunk - ov
    acc, cnt = None, torch.zeros(T, device=x.device)
    s = 0
    while s < T:
        e = min(s + chunk, T)
        seg = head(x[:, s:e, :])[-1]
        if acc is None:
            acc = torch.zeros(1, seg.shape[1], T, device=x.device)
        acc[:, :, s:e] += seg
        cnt[s:e] += 1
        if e == T:
            break
        s += step
    return acc / cnt.clamp(min=1)


def _pkg_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(__file__)))


def main():
    kv = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    src = kv.get("src_feat", "r2plus1d_versatile")
    out = kv.get("out_feat", f"SEQ_{src}")
    ckpt = kv.get("ckpt", "results/checkpoints/temporal_r2plus1d_versatile_transformer/last.ckpt")
    kind = kv.get("kind", "transformer")

    root = _pkg_root()
    src_dir = os.path.join(root, "results", "features", src)
    out_dir = os.path.join(root, "results", "features", out)
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = ckpt if os.path.isabs(ckpt) else os.path.join(root, ckpt)

    files = [f for f in sorted(glob.glob(os.path.join(src_dir, "*.npz"))) if not os.path.basename(f).startswith("_")]
    K = int(np.load(files[0])["labels"].shape[1])
    in_dim = int(np.load(files[0])["logits"].shape[1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head = load_temporal_head(ckpt_path, kind, in_dim, K, device)
    print(f"[apply_temporal] {kind} loaded from {ckpt_path}; {len(files)} videos {src} -> {out}")

    with torch.no_grad():
        for i, f in enumerate(files):
            d = np.load(f, allow_pickle=True)
            x = torch.from_numpy(d["logits"].astype(np.float32)).unsqueeze(0).to(device)  # (1,T,K)
            refined = run_temporal_head(head, x).squeeze(0).transpose(0, 1).cpu().numpy()                 # (T,K)
            np.savez_compressed(os.path.join(out_dir, os.path.basename(f)),
                                logits=refined.astype(np.float32),
                                labels=d["labels"], split=str(d["split"]))
            if (i + 1) % 100 == 0:
                print(f"[apply_temporal] {i+1}/{len(files)}")
    print(f"[apply_temporal] done -> {out_dir}")


if __name__ == "__main__":
    main()
