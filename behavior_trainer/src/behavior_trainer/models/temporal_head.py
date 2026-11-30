"""Modern temporal head for per-frame behaviour refinement (stage 2).

Stage 1 (the two-stream / 3D backbone) gives strong per-frame features but only sees ~11 frames
of context. Behaviours are long bouts (seconds→minutes), so a temporal model over the WHOLE video
sequence refines the frame-wise predictions with long-range context.

Two heads, both mapping a per-frame feature sequence (B, T, D) -> per-frame logits (B, K, T):

  - MS-TCN  (default): Multi-Stage Temporal Convolutional Network — the standard SOTA family for
    temporal action segmentation. Dilated 1D residual convs give an exponential receptive field
    over the whole video at low cost; multiple refinement stages + a T-MSE smoothing loss produce
    clean, non-fragmented bouts. Robust on limited data. (Farha & Gall, CVPR'19; MS-TCN++.)
  - Transformer: positional encoding + TransformerEncoder for global attention (ASFormer-lite).
    More expressive, more data-hungry.

Multi-label (sigmoid) — behaviours can co-occur (e.g. Onnest + Selfgrooming).
"""

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------- MS-TCN -----------------------------
class DilatedResidualLayer(nn.Module):
    def __init__(self, dilation: int, channels: int, dropout: float = 0.5):
        super().__init__()
        self.conv_dilated = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.conv_1x1 = nn.Conv1d(channels, channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = F.relu(self.conv_dilated(x))
        out = self.conv_1x1(out)
        out = self.dropout(out)
        return x + out  # residual


class SingleStageTCN(nn.Module):
    def __init__(self, num_layers: int, channels: int, in_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.conv_in = nn.Conv1d(in_dim, channels, 1)
        # dilation doubles each layer -> receptive field ~ 2^num_layers frames
        self.layers = nn.ModuleList([DilatedResidualLayer(2 ** i, channels, dropout) for i in range(num_layers)])
        self.conv_out = nn.Conv1d(channels, num_classes, 1)

    def forward(self, x):                # x: (B, in_dim, T)
        out = self.conv_in(x)
        for layer in self.layers:
            out = layer(out)
        return self.conv_out(out)        # (B, K, T)


class MSTCN(nn.Module):
    """Multi-stage TCN. Returns a list of per-stage logits (B, K, T) for deep supervision."""

    def __init__(self, in_dim: int, num_classes: int, num_stages: int = 4,
                 num_layers: int = 10, channels: int = 64, dropout: float = 0.5):
        super().__init__()
        self.stage1 = SingleStageTCN(num_layers, channels, in_dim, num_classes, dropout)
        # refinement stages consume the previous stage's per-frame probabilities
        self.stages = nn.ModuleList([
            SingleStageTCN(num_layers, channels, num_classes, num_classes, dropout)
            for _ in range(num_stages - 1)
        ])

    def forward(self, x):                # x: (B, T, D)
        x = x.transpose(1, 2)            # -> (B, D, T)
        out = self.stage1(x)
        outputs = [out]
        for stage in self.stages:
            out = stage(torch.sigmoid(out))   # multi-label -> sigmoid between stages
            outputs.append(out)
        return outputs                   # list of (B, K, T); last is the final prediction


# ------------------------- Transformer ----------------------------
class _PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 20000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):                # (B, T, d_model)
        return x + self.pe[:, : x.size(1)]


class TemporalTransformer(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, d_model: int = 256, nhead: int = 8,
                 num_layers: int = 4, dropout: float = 0.2):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.pos = _PositionalEncoding(d_model)
        enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=4 * d_model,
                                         dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, num_layers)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):                # x: (B, T, D)
        h = self.pos(self.proj(x))
        h = self.encoder(h)
        return [self.head(h).transpose(1, 2)]   # list with one (B, K, T), for a common interface


def build_temporal_head(kind: str, in_dim: int, num_classes: int, **kwargs) -> nn.Module:
    kind = kind.lower()
    if kind in ("mstcn", "ms-tcn", "tcn"):
        return MSTCN(in_dim, num_classes, **kwargs)
    if kind in ("transformer", "asformer"):
        return TemporalTransformer(in_dim, num_classes, **kwargs)
    raise ValueError(f"unknown temporal head '{kind}' (use mstcn|transformer)")


# ----------------------------- Loss -------------------------------
class TemporalSegLoss(nn.Module):
    """Per-frame multi-label focal BCE + T-MSE temporal-smoothing loss, summed over MS-TCN stages.

    T-MSE penalises large frame-to-frame changes in log-probability -> fewer spurious bout
    boundaries (over-segmentation), the key MS-TCN trick for clean ethograms.
    """

    def __init__(self, pos_weight=None, gamma: float = 1.5, label_smoothing: float = 0.05,
                 smooth_weight: float = 0.15, smooth_clip: float = 4.0, ignore_index: int = -1):
        super().__init__()
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)
        self.gamma = float(gamma)
        self.ls = float(label_smoothing) * 2
        self.smooth_weight = float(smooth_weight)
        self.smooth_clip = float(smooth_clip)
        self.ignore_index = ignore_index
        self.eps = 1e-7

    def _focal_bce(self, logits, target):          # logits,target: (B, K, T)
        mask = 1.0 - (target == self.ignore_index).float()
        prob = torch.clamp(torch.sigmoid(logits), self.eps, 1 - self.eps)
        focal = torch.pow(1 - prob, self.gamma) * target * mask + torch.pow(prob, self.gamma) * (1 - target) * mask
        smooth = target * (1 - self.ls) + 0.5 * self.ls
        bce = F.binary_cross_entropy_with_logits(
            logits, smooth, reduction="none",
            pos_weight=self.pos_weight.view(1, -1, 1) if self.pos_weight is not None else None)
        return (bce * focal).mean()

    def _tmse(self, logits):                        # smoothness over time
        logp = F.logsigmoid(logits)
        d = torch.clamp((logp[:, :, 1:] - logp[:, :, :-1]) ** 2, max=self.smooth_clip ** 2)
        return d.mean()

    def forward(self, stage_outputs: List[torch.Tensor], target: torch.Tensor):
        target = target.float()
        loss = 0.0
        for out in stage_outputs:                   # deep supervision: sum over stages
            loss = loss + self._focal_bce(out, target) + self.smooth_weight * self._tmse(out)
        if not torch.isfinite(loss):
            loss = torch.nan_to_num(loss)
        return loss
