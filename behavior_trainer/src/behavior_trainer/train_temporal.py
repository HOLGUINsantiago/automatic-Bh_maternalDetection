"""Stage-2 training: fit a temporal head (MS-TCN / Transformer) on cached per-frame feature
sequences to refine predictions with long-range temporal context. Cheap (features precomputed).

    python -m behavior_trainer.train_temporal --config-name config_temporal feat_name=slow_r50_versatile
    python -m behavior_trainer.train_temporal --config-name config_temporal temporal.kind=transformer
"""

import json
import os
from typing import List

import hydra
import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from .data.sequence_dataset import SequenceDataset
from .models.temporal_head import build_temporal_head, TemporalSegLoss
from .losses import make_loss_weight
from .metrics import per_class_map_auroc, optimal_thresholds, prf_at_thresholds, build_honest_report


def _pkg_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(__file__)))


class TemporalLitModule(L.LightningModule):
    def __init__(self, kind, in_dim, class_names, pos_weight, head_kwargs,
                 loss_gamma, smooth_weight, lr, weight_decay, min_lr, plateau_patience, plateau_factor,
                 modality_split=None, modality_drop=0.0):
        super().__init__()
        # Modality dropout for fused inputs [A | B]: per training sequence, with prob modality_drop one
        # of the two blocks (split at column modality_split) is zeroed, so the head cannot rely on one only.
        self.modality_split, self.modality_drop = modality_split, float(modality_drop or 0.0)
        self.class_names = list(class_names); self.K = len(class_names)
        self.model = build_temporal_head(kind, in_dim=in_dim, num_classes=self.K, **head_kwargs)
        pw = torch.tensor(pos_weight, dtype=torch.float32) if pos_weight is not None else None
        self.criterion = TemporalSegLoss(pos_weight=pw, gamma=loss_gamma, smooth_weight=smooth_weight)
        self.lr, self.weight_decay, self.min_lr = lr, weight_decay, min_lr
        self.plateau_patience, self.plateau_factor = plateau_patience, plateau_factor
        self._vp: List[np.ndarray] = []; self._vy: List[np.ndarray] = []
        self.val_thresholds = None

    def training_step(self, batch, _):
        x, y = batch
        if self.modality_split and self.modality_drop > 0:
            B = x.shape[0]
            r = torch.rand(B, device=x.device)
            drop_a = (r < self.modality_drop / 2).view(B, 1, 1)
            drop_b = ((r >= self.modality_drop / 2) & (r < self.modality_drop)).view(B, 1, 1)
            s = self.modality_split
            x = torch.cat([x[..., :s].masked_fill(drop_a, 0.0), x[..., s:].masked_fill(drop_b, 0.0)], -1)
        loss = self.criterion(self.model(x), y)
        self.log("train_loss", loss, prog_bar=True, on_epoch=True)
        return loss

    def _collect(self, batch):
        x, y = batch
        probs = torch.sigmoid(self.model(x)[-1])        # (B,K,T) final stage
        p = probs.permute(0, 2, 1).reshape(-1, self.K).float().cpu().numpy()   # (B*T, K)
        yy = y.permute(0, 2, 1).reshape(-1, self.K).cpu().numpy()
        m = (yy >= 0).all(axis=1)                        # drop padded frames (label -1)
        return p[m], yy[m]

    def validation_step(self, batch, _):
        p, y = self._collect(batch); self._vp.append(p); self._vy.append(y)

    def on_validation_epoch_end(self):
        if not self._vp:
            return
        probs = np.concatenate(self._vp, 0); labels = np.concatenate(self._vy, 0)
        self._vp.clear(); self._vy.clear()
        ma = per_class_map_auroc(probs, labels)
        def nm(a): a = a[np.isfinite(a)]; return float(a.mean()) if a.size else 0.0
        self.val_thresholds = optimal_thresholds(probs, labels)
        prf = prf_at_thresholds(probs, labels, self.val_thresholds)
        self.log("val_mAP", nm(ma["mAP"][1:]), prog_bar=True)
        self.log("val_f1_valthresh", nm(prf["f1"][1:]), prog_bar=True)
        for k, n in enumerate(self.class_names):
            self.log(f"val_mAP/{n}", float(ma["mAP"][k]))

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=self.plateau_factor,
                                                         patience=self.plateau_patience, min_lr=self.min_lr)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "monitor": "val_mAP"}}


@torch.no_grad()
def _eval_test(lit, test_loader, device, class_names):
    lit.eval().to(device); ps, ys = [], []
    for x, y in test_loader:
        x = x.to(device); p, yy = lit._collect((x, y.to(device)))
        ps.append(p); ys.append(yy)
    probs = np.concatenate(ps, 0); labels = np.concatenate(ys, 0)
    return build_honest_report(probs, labels, class_names, val_thresholds=lit.val_thresholds)


@hydra.main(version_base=None, config_path="../../configs", config_name="config_temporal")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    L.seed_everything(cfg.get("seed", 1337), workers=True)
    class_names = list(cfg.class_names)
    feat_dir = os.path.join(_pkg_root(), "results", "features", cfg.feat_name)

    train_ds = SequenceDataset(feat_dir, "train", window=cfg.window)
    val_ds = SequenceDataset(feat_dir, "val", window=None)
    test_ds = SequenceDataset(feat_dir, "test", window=None)
    in_dim = np.load(train_ds.files[0])["logits"].shape[1]

    pos, neg = train_ds.class_pos_neg()
    pos_weight, _ = make_loss_weight(pos, neg, weight_exp=cfg.loss_weight_exp, weight_max=cfg.loss_weight_max)

    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=cfg.num_workers)
    test_dl = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=cfg.num_workers)

    lit = TemporalLitModule(
        kind=cfg.temporal.kind, in_dim=in_dim, class_names=class_names, pos_weight=pos_weight,
        head_kwargs=OmegaConf.to_container(cfg.temporal.kwargs, resolve=True) if cfg.temporal.get("kwargs") else {},
        loss_gamma=cfg.loss_gamma, smooth_weight=cfg.smooth_weight, lr=cfg.lr, weight_decay=cfg.weight_decay,
        min_lr=cfg.min_lr, plateau_patience=cfg.plateau_patience, plateau_factor=cfg.plateau_factor,
        modality_split=cfg.get("modality_split", None), modality_drop=cfg.get("modality_drop", 0.0))

    run_dir = os.getcwd()
    ckpt_dir = os.path.join(_pkg_root(), "results", "checkpoints", f"temporal_{cfg.feat_name}_{cfg.temporal.kind}")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt = ModelCheckpoint(dirpath=ckpt_dir, monitor="val_mAP", mode="max", save_top_k=1, save_last=True,
                           filename="best-{epoch}-{val_mAP:.3f}")
    cbs = [ckpt]
    if cfg.early_stopping:
        cbs.append(EarlyStopping(monitor="val_mAP", mode="max", patience=cfg.patience))
    trainer = L.Trainer(max_epochs=cfg.max_epochs, accelerator="auto", devices=1, callbacks=cbs,
                        logger=TensorBoardLogger(save_dir=_pkg_root(), name="tb"), log_every_n_steps=5)
    trainer.fit(lit, train_dl, val_dl)

    if ckpt.best_model_path and os.path.isfile(ckpt.best_model_path):
        lit.load_state_dict(torch.load(ckpt.best_model_path, map_location="cpu")["state_dict"])
    report = _eval_test(lit, test_dl, torch.device("cuda" if torch.cuda.is_available() else "cpu"), class_names)
    print("\n[temporal] honest test summary:")
    for k, v in report.summary().items():
        print(f"   {k:36s} {v:.4f}")
    with open(os.path.join(run_dir, "temporal_test_summary.json"), "w") as f:
        json.dump(report.summary(), f, indent=2)

    # register in the same leaderboard as the backbones so the with/without-sequence ablation
    # is one table. run_name marks it as the temporal variant of this feature source.
    from .registry_results import log_run
    from omegaconf import open_dict
    with open_dict(cfg):
        cfg.run_name = f"SEQ_{cfg.feat_name}_{cfg.temporal.kind}"
    log_run(cfg, report, ckpt.best_model_path, run_dir)
    return report.summary().get("mAP_class_mean_nobg", 0.0)


if __name__ == "__main__":
    main()
