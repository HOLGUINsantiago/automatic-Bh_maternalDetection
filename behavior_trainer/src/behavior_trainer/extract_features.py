"""Stage-1 feature cache: run a trained backbone over every frame of every video and save the
per-frame logit sequence (T, K) per video. The temporal head (stage 2) then trains on these
cheap cached sequences instead of re-running the heavy backbone.

    python -m behavior_trainer.extract_features model=clip3d_slow_r50 \
        ckpt_path=results/checkpoints/slow_r50_versatile/best_xxx.ckpt out_name=slow_r50_versatile

Output: results/features/<out_name>/<video_key>.npz  with arrays  logits (T,K) and labels (T,K).
"""

import os

import hydra
import numpy as np
import torch
import lightning as L
from omegaconf import DictConfig, OmegaConf

from .datamodule import BehaviorDataModule
from .models.two_stream import build_two_stream
from .lightning_module import BehaviorLitModule
from .losses import make_loss_weight
from .data.dataset import VideoBehaviorDataset, load_split, discover_records
from torch.utils.data import DataLoader


@torch.no_grad()
def _extract_one(lit, ds, device, num_images, batch_size, num_workers) -> np.ndarray:
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    outs = []
    for x, _ in loader:
        x = x.to(device)
        x = lit._aug_eval.to(device)(x, num_images)
        outs.append(lit.model(x).float().cpu().numpy())   # (b, K) per-frame logits
    return np.concatenate(outs, 0)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg.model))
    class_names = list(cfg.data.class_names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_images = cfg.data.num_flows + 1

    # build model (two-stream or multistream) exactly like training, then load the checkpoint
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
                            aug_cfg=cfg.augmentation, mean=cfg.data.normalization.mean, std=cfg.data.normalization.std)
    ckpt_path = cfg.get("ckpt_path")
    lit.load_state_dict(torch.load(ckpt_path, map_location="cpu")["state_dict"], strict=False)
    lit.eval().to(device)
    print(f"[extract] loaded {ckpt_path}")

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                           "results", "features", str(cfg.get("out_name", "features")))
    os.makedirs(out_dir, exist_ok=True)

    records = discover_records(cfg.data.data_path)
    split = load_split(cfg.data.split_file)
    manifest = {k: sp for sp in ("train", "val", "test") for k in split[sp]}
    # optional: extract only some splits (e.g. +splits=[test] for a fast eval-only cache)
    which = cfg.get("splits", None)
    which = list(which) if which else ["train", "val", "test"]
    all_keys = [k for sp in which for k in split[sp]]
    # optional: extract these keys FIRST (e.g. +keys=[a,b] to get a fast partial result on them)
    pri = cfg.get("keys", None)
    if pri:
        pri = [str(k) for k in pri]
        seen = set(pri)
        all_keys = [k for k in pri if k in all_keys or True] + [k for k in all_keys if k not in seen]
    print(f"[extract] splits={which} -> {len(all_keys)} videos (priorizados: {pri or 0})")

    for i, key in enumerate(all_keys):
        if key not in records:
            continue
        out_f = os.path.join(out_dir, f"{key}.npz")
        if os.path.isfile(out_f):
            continue
        ds = VideoBehaviorDataset(cfg.data.data_path, keys=[key], class_names=class_names,
                                  num_images=num_images, stride=int(cfg.data.get("extract_stride", 1)),
                                  resize=cfg.data.resize, records=records)
        if len(ds) == 0:
            continue
        logits = _extract_one(lit, ds, device, num_images, cfg.trainer.batch_size, cfg.trainer.num_workers)
        labels = np.stack([ds.labels[key][fi] for (_, fi) in ds.index], 0)  # (T, K) aligned
        np.savez_compressed(out_f, logits=logits.astype(np.float32), labels=labels.astype(np.int8),
                            split=manifest.get(key, "train"))
        print(f"[extract] {i+1}/{len(all_keys)} {key}: {logits.shape}")

    # write a small manifest of which split each key belongs to
    np.savez(os.path.join(out_dir, "_manifest.npz"), **{k: v for k, v in manifest.items()})
    print(f"[extract] done -> {out_dir}")


if __name__ == "__main__":
    main()
