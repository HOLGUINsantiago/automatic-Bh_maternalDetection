"""VideoMAE V2 encoder (Wang et al., CVPR'23), re-implemented here so that only the weights are loaded.

The HF repos (OpenGVLab/VideoMAEv2-*) ship the model as remote code; instead this module rebuilds the
same ViT (parameter names identical to modeling_videomaev2.VisionTransformer) and loads model.safetensors
(tensors only, no code execution). Attention uses PyTorch SDPA; the math is the original one
(qkv without bias + separate q/v biases, fixed sin-cos positions, pre-norm blocks, no layer scale).
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

CONFIGS = {   # model_config of each HF repo (config.json)
    "OpenGVLab/VideoMAEv2-giant": dict(patch_size=14, embed_dim=1408, depth=40, num_heads=16,
                                       mlp_ratio=48 / 11, img_size=224, num_frames=16, tubelet_size=2),
    "OpenGVLab/VideoMAEv2-Huge": dict(patch_size=16, embed_dim=1280, depth=32, num_heads=16,
                                      mlp_ratio=4.0, img_size=224, num_frames=16, tubelet_size=2),
}


def sinusoid_table(n: int, d: int) -> torch.Tensor:
    pos = np.arange(n)[:, None] / np.power(10000, 2 * (np.arange(d) // 2) / d)[None, :]
    pos[:, 0::2], pos[:, 1::2] = np.sin(pos[:, 0::2]), np.cos(pos[:, 1::2])
    return torch.tensor(pos, dtype=torch.float32).unsqueeze(0)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(dim))
        self.v_bias = nn.Parameter(torch.zeros(dim))
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))
        q, k, v = F.linear(x, self.qkv.weight, bias).reshape(B, N, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C))


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(dim, eps=1e-6), Attention(dim, heads)
        self.norm2, self.mlp = nn.LayerNorm(dim, eps=1e-6), Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, dim: int, patch: int, tubelet: int):
        super().__init__()
        self.proj = nn.Conv3d(3, dim, (tubelet, patch, patch), (tubelet, patch, patch))

    def forward(self, x):                              # (B, C, T, H, W)
        return self.proj(x).flatten(2).transpose(1, 2)


class VideoMAEv2Encoder(nn.Module):
    def __init__(self, patch_size, embed_dim, depth, num_heads, mlp_ratio, img_size, num_frames, tubelet_size):
        super().__init__()
        self.embed_dim, self.img_size, self.with_cp = embed_dim, img_size, False
        self.patch_embed = PatchEmbed(embed_dim, patch_size, tubelet_size)
        n = (img_size // patch_size) ** 2 * (num_frames // tubelet_size)
        self.register_buffer("pos_embed", sinusoid_table(n, embed_dim), persistent=False)
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(self, x):                              # (B, C, T, H, W) at img_size -> tokens (B, N, D)
        x = self.patch_embed(x)
        x = x + self.pos_embed.to(x.dtype)
        for blk in self.blocks:
            x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False) \
                if self.with_cp and torch.is_grad_enabled() else blk(x)
        return self.norm(x)


def load_videomae_v2(repo: str, revision: str) -> VideoMAEv2Encoder:
    """Build the encoder and load model.safetensors of the pinned HF revision (strict)."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    enc = VideoMAEv2Encoder(**CONFIGS[repo])
    sd = load_file(hf_hub_download(repo, "model.safetensors", revision=revision))
    sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    # the repos hold the whole MAE (encoder + decoder): keep the encoder only
    sd = {k: v for k, v in sd.items()
          if not k.startswith(("head.", "fc_norm.", "decoder.", "encoder_to_decoder.", "mask_token"))}
    enc.load_state_dict(sd, strict=True)
    return enc
