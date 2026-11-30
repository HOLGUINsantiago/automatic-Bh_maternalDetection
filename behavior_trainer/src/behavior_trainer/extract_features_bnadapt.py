"""Test-time BatchNorm adaptation (AdaBN) — UNSUPERVISED OOD calibration, zero labels.

New cages shift the feature distribution -> the backbone's BatchNorm running stats (fit on training)
are wrong -> logits miscalibrate. Fix (no labels): per NEW video, RESET BN stats and recompute them
from THAT video's frames (2 passes: pass 1 accumulates the video's mean/var, pass 2 extracts with the
adapted stats). Everything else frozen. Produces a logit cache like extract_features, comparable to the
non-adapted one to measure whether adaptation alone (no annotations) recovers OOD performance.

    python -m behavior_trainer.extract_features_bnadapt model=clip3d_r2plus1d data=heldout \
        data.split_file=.../heldout_short.yaml ckpt_path=.../best_versatile.ckpt out_name=heldout_champion_bn +splits=[test]
"""
import os

import hydra
import numpy as np
import torch
import torch.nn as nn
import lightning as L
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from .lightning_module import BehaviorLitModule
from .data.dataset import VideoBehaviorDataset, load_split, discover_records

BN = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)


def _set_bn_adapt(model):
    """Reset BN running stats and put BN in cumulative-average mode so a forward pass recomputes them."""
    for m in model.modules():
        if isinstance(m, BN):
            m.reset_running_stats(); m.momentum = None; m.train()


def _set_bn_eval(model):
    for m in model.modules():
        if isinstance(m, BN):
            m.eval()


@torch.no_grad()
def _extract_one_bn(lit, ds, device, num_images, batch_size, num_workers):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    lit.model.eval()
    _set_bn_adapt(lit.model)                       # pass 1: adapt BN to THIS video
    for x, _ in loader:
        x = lit._aug_eval.to(device)(x.to(device), num_images)
        lit.model(x)
    _set_bn_eval(lit.model)                         # pass 2: extract with adapted BN
    outs = []
    for x, _ in loader:
        x = lit._aug_eval.to(device)(x.to(device), num_images)
        outs.append(lit.model(x).float().cpu().numpy())
    return np.concatenate(outs, 0)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig):
    class_names = list(cfg.data.class_names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_images = cfg.data.num_flows + 1

    from .models.multistream import build_multistream
    assert "streams" in cfg.model, "bnadapt expects a stream config (e.g. clip3d_r2plus1d)"
    model = build_multistream(
        streams=OmegaConf.to_container(cfg.model.streams, resolve=True), num_classes=len(class_names),
        num_flows=cfg.data.num_flows, flow_generator_name=cfg.data.flow_generator,
        flow_checkpoint=cfg.data.flow_checkpoint, flow_div=cfg.data.flow_div,
        pretrained=False, drop_rate=cfg.model.get("drop_rate", 0.25))
    lit = BehaviorLitModule(model=model, class_names=class_names, num_images=num_images, pos_weight=None,
                            aug_cfg=cfg.augmentation, mean=cfg.data.normalization.mean, std=cfg.data.normalization.std)
    ckpt_path = cfg.get("ckpt_path")
    lit.load_state_dict(torch.load(ckpt_path, map_location="cpu")["state_dict"], strict=False)
    lit.to(device)
    # snapshot pristine weights so we can restore BN stats before each video (no leakage between videos)
    pristine = {k: v.clone() for k, v in lit.model.state_dict().items()}
    print(f"[bnadapt] loaded {ckpt_path}")

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                           "results", "features", str(cfg.get("out_name", "features")))
    os.makedirs(out_dir, exist_ok=True)
    records = discover_records(cfg.data.data_path)
    split = load_split(cfg.data.split_file)
    manifest = {k: sp for sp in ("train", "val", "test") for k in split[sp]}
    which = cfg.get("splits", None); which = list(which) if which else ["train", "val", "test"]
    all_keys = [k for sp in which for k in split[sp]]
    print(f"[bnadapt] splits={which} -> {len(all_keys)} videos")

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
        lit.model.load_state_dict(pristine)          # restore original BN stats before adapting to this video
        logits = _extract_one_bn(lit, ds, device, num_images, cfg.trainer.batch_size, cfg.trainer.num_workers)
        labels = np.stack([ds.labels[key][fi] for (_, fi) in ds.index], 0)
        np.savez_compressed(out_f, logits=logits.astype(np.float32), labels=labels.astype(np.int8),
                            split=manifest.get(key, "train"))
        print(f"[bnadapt] {i+1}/{len(all_keys)} {key}: {logits.shape}")
    print(f"[bnadapt] done -> {out_dir}")


if __name__ == "__main__":
    main()
