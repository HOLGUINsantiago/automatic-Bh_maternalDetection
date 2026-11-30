"""Rich MULTI-SCALE feature cache for the temporal head (stage 2).

Instead of the 10-dim stage-1 logits, hook several layers of the champion's 3D backbone and
global-average-pool each per clip, then concatenate -> a per-frame multi-scale feature vector:

    layer1(64) + layer2(128) + layer3(256) + layer4(512) = 960-dim   (R(2+1)D-18)

Early layers = fine motion/texture (grooming strokes, pup handling); deep layers = semantics.
The temporal head trained on these can *see the image* (via features) + temporal context, so it
can recover missed bouts, not just smooth the label sequence.

    python -m behavior_trainer.extract_features_rich \
        ckpt=results/checkpoints/clip3d_versatile/best_versatile.ckpt out_name=r2plus1d_versatile_rich
"""

import glob
import os
import sys

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .models.multistream import build_multistream
from .data.augment import build_gpu_augment
from .data.dataset import VideoBehaviorDataset, load_split, discover_records


def _root():
    return os.path.dirname(os.path.dirname(os.path.dirname(__file__)))


def main():
    kv = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    ckpt = kv.get("ckpt", "results/checkpoints/clip3d_versatile/best_versatile.ckpt")
    out_name = kv.get("out_name", "r2plus1d_versatile_rich")
    layers = kv.get("layers", "layer1,layer2,layer3,layer4").split(",")
    bs = int(kv.get("batch_size", 8)); nw = int(kv.get("num_workers", 4))

    root = _root()
    with open(os.path.join(root, "configs", "data", "maternal.yaml"), encoding="utf-8") as f:
        data = yaml.safe_load(f)
    with open(os.path.join(root, "configs", "augmentation", "versatile.yaml"), encoding="utf-8") as f:
        aug_cfg = yaml.safe_load(f)
    class_names = list(data["class_names"]); K = len(class_names)
    num_images = data["num_flows"] + 1
    stride = int(kv.get("extract_stride", data.get("extract_stride", 4)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_multistream([{"type": "rgb3d", "backbone": "r2plus1d_18", "weight": 1.0}],
                              num_classes=K, num_flows=data["num_flows"], flow_checkpoint=None, pretrained=False)
    ck = ckpt if os.path.isabs(ckpt) else os.path.join(root, ckpt)
    sd = torch.load(ck, map_location="cpu")["state_dict"]
    sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    model.load_state_dict(sd, strict=False)
    model.eval().to(device)
    bb = model.streams[0]                      # r2plus1d_18

    feats = {}
    for name in layers:
        getattr(bb, name).register_forward_hook(lambda m, i, o, n=name: feats.__setitem__(n, o))
    aug = build_gpu_augment(aug_cfg, data["normalization"]["mean"], data["normalization"]["std"], train=False).to(device)

    out_dir = os.path.join(root, "results", "features", out_name)
    os.makedirs(out_dir, exist_ok=True)
    records = discover_records(data["data_path"]); split = load_split(data["split_file"])
    manifest = {k: sp for sp in ("train", "val", "test") for k in split[sp]}
    keys = split["train"] + split["val"] + split["test"]

    @torch.no_grad()
    def extract(ds):
        loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)
        out = []
        for x, _ in loader:
            x = aug(x.to(device), num_images)                       # (N, T*3, H, W) normalised
            n, _, h, w = x.shape
            clip = x.view(n, num_images, 3, h, w).permute(0, 2, 1, 3, 4).contiguous()  # (N,3,T,H,W)
            feats.clear(); bb(clip)
            pooled = [feats[name].mean(dim=(2, 3, 4)) for name in layers]              # each (N, C)
            out.append(torch.cat(pooled, dim=1).float().cpu().numpy())                  # (N, sum C)
        return np.concatenate(out, 0)

    for i, key in enumerate(keys):
        if key not in records:
            continue
        out_f = os.path.join(out_dir, f"{key}.npz")
        if os.path.isfile(out_f):
            continue
        ds = VideoBehaviorDataset(data["data_path"], keys=[key], class_names=class_names,
                                  num_images=num_images, stride=stride, resize=data["resize"], records=records)
        if len(ds) == 0:
            continue
        rich = extract(ds)
        labels = np.stack([ds.labels[key][fi] for (_, fi) in ds.index], 0)
        np.savez_compressed(out_f, logits=rich.astype(np.float32), labels=labels.astype(np.int8),
                            split=manifest.get(key, "train"))
        if (i + 1) % 50 == 0:
            print(f"[rich] {i+1}/{len(keys)} {key}: {rich.shape}")
    print(f"[rich] done -> {out_dir} (dim={rich.shape[1] if 'rich' in dir() else '?'})")


if __name__ == "__main__":
    main()
