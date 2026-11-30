"""LightningModule (2.x) that trains the two-stream classifier with honest model selection.

- GPU augmentation is applied in ``on_after_batch_transfer`` (train vs eval pipelines).
- Checkpoint selection uses **val mAP** (threshold-free), never oracle F1.
- Also fits per-class thresholds on validation each epoch so evaluation/inference can use
  deployment-realistic thresholds instead of 0.5.
"""

from typing import List, Optional, Sequence

import numpy as np
import torch
import lightning as L

from .losses import BinaryFocalLoss
from .metrics import per_class_map_auroc, optimal_thresholds, prf_at_thresholds
from .data.augment import build_gpu_augment


class BehaviorLitModule(L.LightningModule):
    def __init__(self, model, class_names: List[str], num_images: int,
                 pos_weight: Optional[np.ndarray], aug_cfg, mean: Sequence[float], std: Sequence[float],
                 loss_gamma: float = 1.5, label_smoothing: float = 0.05,
                 lr: float = 1e-4, weight_decay: float = 1e-4, min_lr: float = 1e-7,
                 plateau_patience: int = 5, plateau_factor: float = 0.5):
        super().__init__()
        self.save_hyperparameters(ignore=["model", "pos_weight", "aug_cfg"])
        self.model = model
        self.class_names = list(class_names)
        self.K = len(class_names)
        self.num_images = num_images
        pw = torch.tensor(pos_weight, dtype=torch.float32) if pos_weight is not None else None
        self.criterion = BinaryFocalLoss(pos_weight=pw, gamma=loss_gamma, label_smoothing=label_smoothing)
        self.lr, self.weight_decay, self.min_lr = lr, weight_decay, min_lr
        self.plateau_patience, self.plateau_factor = plateau_patience, plateau_factor
        # Augmentations are deterministic transforms with NO learnable params. Store them OUTSIDE
        # the module registry (object.__setattr__) so they never enter the checkpoint's state_dict
        # -> changing the aug pipeline can't break resume, and checkpoints stay portable.
        object.__setattr__(self, "_aug_train", build_gpu_augment(aug_cfg, mean, std, train=True))
        object.__setattr__(self, "_aug_eval", build_gpu_augment(aug_cfg, mean, std, train=False))
        self._val_p: List[np.ndarray] = []
        self._val_y: List[np.ndarray] = []
        self.val_thresholds: Optional[np.ndarray] = None

    def on_after_batch_transfer(self, batch, dataloader_idx):
        x, y = batch
        aug = self._aug_train if self.trainer.training else self._aug_eval
        x = aug.to(x.device)(x, self.num_images)   # aug isn't a submodule -> move it manually
        return x, y

    def training_step(self, batch, _):
        x, y = batch
        loss = self.criterion(self.model(x), y)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, _):
        x, y = batch
        logits = self.model(x)
        loss = self.criterion(logits, y)
        self.log("val_loss", loss, prog_bar=True, on_epoch=True)
        self._val_p.append(torch.sigmoid(logits).float().cpu().numpy())
        self._val_y.append(y.int().cpu().numpy())

    def on_validation_epoch_end(self):
        if not self._val_p:
            return
        probs = np.concatenate(self._val_p, 0)
        labels = np.concatenate(self._val_y, 0)
        self._val_p.clear(); self._val_y.clear()
        ma = per_class_map_auroc(probs, labels)

        def _nm(a):  # nan-mean that stays quiet on an all-NaN slice (e.g. sanity check)
            a = a[np.isfinite(a)]
            return float(a.mean()) if a.size else 0.0

        map_nobg = _nm(ma["mAP"][1:]) if self.K > 1 else _nm(ma["mAP"])
        self.val_thresholds = optimal_thresholds(probs, labels)  # for deployment-realistic eval
        prf = prf_at_thresholds(probs, labels, self.val_thresholds)
        f1_nobg = _nm(prf["f1"][1:]) if self.K > 1 else _nm(prf["f1"])
        self.log("val_mAP", map_nobg, prog_bar=True)                 # <- checkpoint metric
        self.log("val_f1_valthresh", f1_nobg, prog_bar=True)
        # per-class curves for TensorBoard: mAP, F1 (at val threshold), precision, recall
        for k, name in enumerate(self.class_names):
            self.log(f"val_mAP/{name}", float(ma["mAP"][k]))
            self.log(f"val_f1/{name}", float(prf["f1"][k]))
            self.log(f"val_precision/{name}", float(prf["precision"][k]))
            self.log(f"val_recall/{name}", float(prf["recall"][k]))

    def configure_optimizers(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=self.plateau_factor, patience=self.plateau_patience, min_lr=self.min_lr)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "monitor": "val_mAP"}}
