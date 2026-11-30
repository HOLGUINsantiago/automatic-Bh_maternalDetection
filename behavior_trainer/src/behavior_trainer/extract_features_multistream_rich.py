"""Rich BIG-DIM feature cache for the temporal head, from a MULTI-STREAM model (e.g. the eat_drink
fix: spatial2d + flow2d + rgb3d). Unlike ``extract_features_rich`` (single rgb3d backbone, layer1-4),
this hooks the PENULTIMATE (pre-classifier) features of EACH stream and concatenates them:

    spatial2d(resnet50 2048) + flow2d(resnet50 2048) + rgb3d(r2plus1d 512) = 4608-dim per frame

So the temporal head sees appearance + explicit motion (flow) + learned spatiotemporal features --
exactly the multi-stream advantage that fixed the Eat_drink location shortcut / rescued Groomingpups.

    python -m behavior_trainer.extract_features_multistream_rich \
        model=threestream_r3d augmentation=versatile \
        ckpt_path=results/checkpoints/eatfix_threestream/best_eatfix.ckpt \
        out_name=eatfix_threestream_rich
"""

import os

import hydra
import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from .lightning_module import BehaviorLitModule
from .data.dataset import VideoBehaviorDataset, load_split, discover_records


def _last_linear(module: nn.Module) -> nn.Module:
    last = None
    for m in module.modules():
        if isinstance(m, nn.Linear):
            last = m
    return last


@torch.no_grad()
def _extract_one(lit, streams_feats, ds, device, num_images, batch_size, num_workers) -> np.ndarray:
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    outs = []
    for x, _ in loader:
        x = x.to(device)
        x = lit._aug_eval.to(device)(x, num_images)
        streams_feats.clear()
        lit.model(x)                                  # fires hooks, fills streams_feats
        pooled = []
        for i in sorted(streams_feats):
            f = streams_feats[i]
            if f.dim() > 2:                           # safety: pool any leftover spatial dims
                f = f.mean(dim=tuple(range(2, f.dim())))
            pooled.append(f.float())
        outs.append(torch.cat(pooled, dim=1).cpu().numpy())
    return np.concatenate(outs, 0)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig):
    assert "streams" in cfg.model, "this extractor is for multi-stream configs only"
    class_names = list(cfg.data.class_names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_images = cfg.data.num_flows + 1

    from .models.multistream import build_multistream
    model = build_multistream(
        streams=OmegaConf.to_container(cfg.model.streams, resolve=True), num_classes=len(class_names),
        num_flows=cfg.data.num_flows, flow_generator_name=cfg.data.flow_generator,
        flow_checkpoint=cfg.data.flow_checkpoint, flow_div=cfg.data.flow_div,
        pretrained=False, drop_rate=cfg.model.get("drop_rate", 0.25))
    lit = BehaviorLitModule(model=model, class_names=class_names, num_images=num_images, pos_weight=None,
                            aug_cfg=cfg.augmentation, mean=cfg.data.normalization.mean, std=cfg.data.normalization.std)
    ckpt_path = cfg.get("ckpt_path")
    lit.load_state_dict(torch.load(ckpt_path, map_location="cpu")["state_dict"], strict=False)
    lit.eval().to(device)

    # hook each stream's penultimate features (input to its final Linear classifier)
    streams_feats = {}
    for i, stream in enumerate(model.streams):
        lin = _last_linear(stream)
        lin.register_forward_hook(lambda m, inp, out, i=i: streams_feats.__setitem__(i, inp[0].detach()))
    dims = [f"stream{i}" for i in range(len(model.streams))]
    print(f"[msrich] loaded {ckpt_path}; hooking penultimate of {len(model.streams)} streams {dims}")

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                           "results", "features", str(cfg.get("out_name", "features")))
    os.makedirs(out_dir, exist_ok=True)

    records = discover_records(cfg.data.data_path)
    split = load_split(cfg.data.split_file)
    manifest = {k: sp for sp in ("train", "val", "test") for k in split[sp]}
    which = cfg.get("splits", None)
    which = list(which) if which else ["train", "val", "test"]
    all_keys = [k for sp in which for k in split[sp]]
    print(f"[msrich] splits={which} -> {len(all_keys)} videos")

    for i, key in enumerate(all_keys):
        if key not in records:
            continue
        out_f = os.path.join(out_dir, f"{key}.npz")
        if os.path.isfile(out_f):
            continue
        ds = VideoBehaviorDataset(cfg.data.data_path, keys=[key], class_names=class_names,
                                  num_images=num_images, stride=int(cfg.data.get("extract_stride", 4)),
                                  resize=cfg.data.resize, records=records)
        if len(ds) == 0:
            continue
        feats = _extract_one(lit, streams_feats, ds, device, num_images,
                             cfg.trainer.batch_size, cfg.trainer.num_workers)
        labels = np.stack([ds.labels[key][fi] for (_, fi) in ds.index], 0)
        np.savez_compressed(out_f, logits=feats.astype(np.float32), labels=labels.astype(np.int8),
                            split=manifest.get(key, "train"))
        if (i + 1) % 25 == 0:
            print(f"[msrich] {i+1}/{len(all_keys)} {key}: {feats.shape}")
    print(f"[msrich] done -> {out_dir}")


if __name__ == "__main__":
    main()
