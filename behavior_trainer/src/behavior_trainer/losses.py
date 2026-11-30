"""Loss functions and class weighting, ported from DeepEthogram with the P2 fixes baked in.

- ``BinaryFocalLoss``: multi-label focal BCE with per-class ``pos_weight``, focal ``gamma``,
  ``label_smoothing`` and ``ignore_index`` masking. Ported from
  deepethogram/feature_extractor/losses.py::BinaryFocalLoss.
- ``make_loss_weight``: per-class positive weighting = (num_neg/num_pos) ** weight_exp,
  ported from deepethogram/data/utils.py::make_loss_weight, with an explicit ``weight_max``
  cap (P2) so ultra-rare classes cannot hijack the gradient.
"""

from typing import Optional, Tuple

import numpy as np
import torch
from torch import nn


class BinaryFocalLoss(nn.Module):
    """Multi-label focal BCE. gamma=0 reduces to weighted BCE.

    Parameters
    ----------
    pos_weight : per-class weight on positive examples (K,), or None.
    gamma : focal exponent; higher = focus on hard/misclassified examples.
    label_smoothing : soften 0/1 targets to smoothing/1-smoothing.
    ignore_index : label value to mask out of the loss (default -1).
    """

    def __init__(self, pos_weight: Optional[torch.Tensor] = None, gamma: float = 1.0,
                 label_smoothing: float = 0.05, ignore_index: int = -1):
        super().__init__()
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)
        self.bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
        self.gamma = float(gamma)
        self.ignore_index = ignore_index
        self.eps = 1e-7
        # match DEG convention: multiply by 2 so smoothing=0.1 => target 0.1
        self.label_smoothing = float(label_smoothing) * 2

    def forward(self, logits: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        if logits.shape != label.shape and (1, *label.shape) == logits.shape:
            label = label.unsqueeze(0)
        assert logits.shape == label.shape, f"logits {logits.shape} vs label {label.shape}"
        label = label.float()

        mask = 1.0 - (label == self.ignore_index).float()
        prob = torch.clamp(torch.sigmoid(logits), self.eps, 1 - self.eps)
        # focal modulation: (1-p)^g on positives, p^g on negatives
        focal = torch.pow(1 - prob, self.gamma) * label * mask + torch.pow(prob, self.gamma) * (1 - label) * mask

        smooth = label * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        bce = self.bce(logits, smooth)
        loss = (bce * focal).sum(dim=1)  # sum over classes
        loss = loss.mean()  # mean over batch

        # Don't crash on a non-finite batch (fp16 overflow): AMP's GradScaler skips the step.
        if not torch.isfinite(loss):
            loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)
        return loss


def make_loss_weight(num_pos: np.ndarray, num_neg: np.ndarray,
                     weight_exp: float = 0.75, weight_max: Optional[float] = 15.0
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """Return (pos_weight, softmax_weight) for per-class weighting.

    pos_weight = clip((num_neg/num_pos) ** weight_exp, max=weight_max).
    softmax_weight = normalized (1/count) ** weight_exp (for reference / samplers).
    """
    num_pos = np.asarray(num_pos, dtype=np.float64)
    num_neg = np.asarray(num_neg, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        pos_weight = num_neg / num_pos
    pos_weight[~np.isfinite(pos_weight)] = 1.0
    pos_weight[pos_weight == 0] = 1.0
    pos_weight = pos_weight ** weight_exp
    if weight_max is not None and weight_max > 0:
        pos_weight = np.minimum(pos_weight, float(weight_max))
    pos_weight = np.nan_to_num(pos_weight, nan=1.0, posinf=float(weight_max or 1.0), neginf=0.0)

    counts = num_pos.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        softmax_weight = 1.0 / counts
    softmax_weight = np.nan_to_num(softmax_weight, nan=0.0, posinf=0.0, neginf=0.0)
    s = softmax_weight.sum()
    if s > 0:
        softmax_weight = (softmax_weight / s) ** weight_exp
    return pos_weight.astype(np.float32), softmax_weight.astype(np.float32)
