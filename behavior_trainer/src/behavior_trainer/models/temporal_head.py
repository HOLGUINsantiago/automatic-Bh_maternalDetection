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
import torch.utils.checkpoint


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


# --------------------------- BiGRU --------------------------------
class TemporalBiGRU(nn.Module):
    """Bidirectional GRU: linear in T, no positional limit (1-hour sessions in one pass)."""

    def __init__(self, in_dim: int, num_classes: int, hidden: int = 192, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.rnn = nn.GRU(hidden, hidden, num_layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.head = nn.Linear(2 * hidden, num_classes)

    def forward(self, x):                # x: (B, T, D)
        h, _ = self.rnn(self.proj(x))
        return [self.head(h).transpose(1, 2)]


# --------------------------- Mamba --------------------------------
def _selective_scan(u, dt, A, Bm, Cm):
    """Mamba selective scan h_t = exp(dt_t A) h_{t-1} + dt_t B_t u_t, y_t = C_t . h_t, in parallel over T.

    Pure PyTorch (no mamba_ssm kernel; that package has no build for this torch/CUDA): log-space
    cumulative scan with logcumsumexp on the positive and negative parts of the input, in float64.
    u, dt: (B, T, D); A: (D, N) negative; Bm, Cm: (B, T, N) -> (B, T, D)."""
    la = (dt.unsqueeze(-1) * A).clamp(min=-20.0).double()          # log decay per step (B,T,D,N)
    cum = la.cumsum(1)
    b = ((dt * u).unsqueeze(-1) * Bm.unsqueeze(2)).double()
    tiny = 1e-300
    hp = torch.exp(cum + torch.logcumsumexp(torch.log(F.relu(b) + tiny) - cum, 1))
    hn = torch.exp(cum + torch.logcumsumexp(torch.log(F.relu(-b) + tiny) - cum, 1))
    return ((hp - hn) * Cm.unsqueeze(2).double()).sum(-1).to(u.dtype)


class _MambaMixer(nn.Module):
    """One-direction Mamba (S6) mixer: in_proj -> causal depthwise conv -> selective SSM -> gate -> out_proj."""

    def __init__(self, d: int, d_state: int = 16, expand: int = 2, d_conv: int = 4):
        super().__init__()
        di, self.N, self.r = expand * d, d_state, max(1, math.ceil(d / 16))
        self.in_proj = nn.Linear(d, 2 * di)
        self.conv = nn.Conv1d(di, di, d_conv, groups=di, padding=d_conv - 1)
        self.x_proj = nn.Linear(di, self.r + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.r, di)
        dt = torch.exp(torch.rand(di) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))      # softplus^-1(dt)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float().repeat(di, 1)))
        self.D = nn.Parameter(torch.ones(di))
        self.out_proj = nn.Linear(di, d)

    def forward(self, x):                # (B, T, d)
        T = x.shape[1]
        u, z = self.in_proj(x).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :T].transpose(1, 2))
        dt, Bm, Cm = self.x_proj(u).split([self.r, self.N, self.N], -1)
        dt = F.softplus(self.dt_proj(dt))
        args = (u.float(), dt.float(), -torch.exp(self.A_log.float()), Bm.float(), Cm.float())
        if torch.is_grad_enabled():      # the (B,T,D,N) float64 intermediates are big: recompute in backward
            y = torch.utils.checkpoint.checkpoint(_selective_scan, *args, use_reentrant=False)
        else:
            y = _selective_scan(*args)
        return self.out_proj((y + u * self.D) * F.silu(z))


class TemporalMamba(nn.Module):
    """Bidirectional Mamba (Vim/BiMamba style): each layer = forward + time-reversed mixer, pre-norm residual."""

    def __init__(self, in_dim: int, num_classes: int, d_model: int = 128, num_layers: int = 4,
                 d_state: int = 16, dropout: float = 0.2):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.fwd = nn.ModuleList([_MambaMixer(d_model, d_state) for _ in range(num_layers)])
        self.bwd = nn.ModuleList([_MambaMixer(d_model, d_state) for _ in range(num_layers)])
        self.drop = nn.Dropout(dropout)
        self.norm_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):                # x: (B, T, D)
        h = self.proj(x)
        for n, f, b in zip(self.norms, self.fwd, self.bwd):
            y = n(h)
            h = h + self.drop(f(y) + b(y.flip(1)).flip(1))
        return [self.head(self.norm_out(h)).transpose(1, 2)]


# Default kwargs per head (used when the config gives none, and by apply_temporal to rebuild checkpoints).
HEAD_KWARGS = {
    "transformer": dict(d_model=256, nhead=8, num_layers=4, dropout=0.2),
    "mstcn": dict(num_stages=4, num_layers=10, channels=64, dropout=0.5),
    "bigru": dict(hidden=192, num_layers=2, dropout=0.3),
    "mamba": dict(d_model=128, num_layers=4, d_state=16, dropout=0.2),
}
_ALIASES = {"ms-tcn": "mstcn", "tcn": "mstcn", "asformer": "transformer", "gru": "bigru", "bimamba": "mamba"}
_HEADS = {"mstcn": MSTCN, "transformer": TemporalTransformer, "bigru": TemporalBiGRU, "mamba": TemporalMamba}


def build_temporal_head(kind: str, in_dim: int, num_classes: int, **kwargs) -> nn.Module:
    kind = _ALIASES.get(kind.lower(), kind.lower())
    if kind not in _HEADS:
        raise ValueError(f"unknown temporal head '{kind}' (use {'|'.join(_HEADS)})")
    return _HEADS[kind](in_dim, num_classes, **{**HEAD_KWARGS[kind], **kwargs})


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
