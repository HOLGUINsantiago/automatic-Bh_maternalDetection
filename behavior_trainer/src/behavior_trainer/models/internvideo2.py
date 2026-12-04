"""InternVideo2 vision encoder (Wang et al., ECCV'24), re-implemented so that only the weights are loaded.

Same parameter names as the official InternVideo2/single_modality/models/internvideo2.py, without its
flash-attn / fused-kernel dependencies: RMSNorm pre-norm blocks with LayerScale, RMS qk-normalisation over
the full width, no qkv bias, tubelet 1 (16 frames -> 16 x 256 patch tokens + cls), learned joint position
embedding. The fused path (DropoutAddRMSNorm with prenorm residual + FusedMLP with tanh-GELU) is
mathematically this standard pre-norm block. The Kinetics classifier (clip_projector, fc_norm, head) is
dropped: tokens go to our own attentive probe. The checkpoint is a .pth read with weights_only=True.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

CONFIGS = {"1B": dict(embed_dim=1408, depth=40, num_heads=16, mlp_ratio=48 / 11, patch_size=14,
                      img_size=224, num_frames=16, tubelet_size=1)}


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)).to(dt)


class LayerScale(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return (x.float() * self.gamma.float()).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d)
        self.q_norm, self.k_norm = RMSNorm(d), RMSNorm(d)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, C).unbind(2)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = (t.reshape(B, N, self.h, -1).transpose(1, 2) for t in (q, k, v))
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C))


class Mlp(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, hidden), nn.Linear(hidden, d)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, d: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.norm1, self.attn, self.ls1 = RMSNorm(d), Attention(d, heads), LayerScale(d)
        self.norm2, self.mlp, self.ls2 = RMSNorm(d), Mlp(d, int(d * mlp_ratio)), LayerScale(d)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, d: int, patch: int, tubelet: int):
        super().__init__()
        self.proj = nn.Conv3d(3, d, (tubelet, patch, patch), (tubelet, patch, patch))

    def forward(self, x):                              # (B, C, T, H, W) -> (B, T*HW, D)
        return self.proj(x).flatten(2).transpose(1, 2)


class InternVideo2Encoder(nn.Module):
    def __init__(self, embed_dim, depth, num_heads, mlp_ratio, patch_size, img_size, num_frames, tubelet_size):
        super().__init__()
        self.embed_dim, self.img_size, self.with_cp = embed_dim, img_size, False
        self.patch_embed = PatchEmbed(embed_dim, patch_size, tubelet_size)
        n = (img_size // patch_size) ** 2 * (num_frames // tubelet_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, embed_dim))
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.Identity()                      # the official encoder has no final norm

    def forward(self, x):                              # (B, C, T, H, W) at img_size -> tokens (B, 1+N, D)
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1).to(x.dtype), x], 1) + self.pos_embed.to(x.dtype)
        for blk in self.blocks:
            x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False) \
                if self.with_cp and torch.is_grad_enabled() else blk(x)
        return x


def load_internvideo2(path: str, size: str = "1B") -> InternVideo2Encoder:
    enc = InternVideo2Encoder(**CONFIGS[size])
    ck = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("module", "model", "state_dict"):
        if isinstance(ck, dict) and key in ck and isinstance(ck[key], dict):
            ck = ck[key]
    sd = {k.removeprefix("module.").removeprefix("vision_encoder."): v for k, v in ck.items()}
    sd = {k: v for k, v in sd.items() if not k.startswith(("clip_projector.", "fc_norm.", "head.", "fc_dropout."))}
    enc.load_state_dict(sd, strict=True)
    return enc
