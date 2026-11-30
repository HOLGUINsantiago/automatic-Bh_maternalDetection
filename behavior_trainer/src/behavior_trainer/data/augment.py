"""Configurable GPU augmentation (kornia), applied coherently across the stacked clip.

The stacked input (N, T*3, H, W) is reshaped to (N, 3, T, H, W) and passed through a kornia
``VideoSequential`` with ``same_on_frame=True`` so every geometric/photometric transform is
IDENTICAL across the T frames — essential, otherwise the optic flow computed downstream would
be corrupted. Behaviour-safe defaults: horizontal flip ON, vertical flip OFF (nest orientation
matters), mild rotation, photometric jitter, optional Gaussian blur / grayscale.

Ported and extended from deepethogram/data/augs.py.
"""

from typing import List, Sequence

import torch
import torch.nn as nn


def build_gpu_augment(aug_cfg, mean: Sequence[float], std: Sequence[float], train: bool) -> "GpuAugment":
    return GpuAugment(aug_cfg, mean, std, train)


class GpuAugment(nn.Module):
    def __init__(self, cfg, mean: Sequence[float], std: Sequence[float], train: bool):
        super().__init__()
        import kornia.augmentation as K
        from kornia.augmentation.container import VideoSequential

        g = lambda k, d: float(getattr(cfg, k, cfg.get(k, d) if isinstance(cfg, dict) else d))
        tfms: List[nn.Module] = []
        if train:
            if g("LR", 0.5) > 0:
                tfms.append(K.RandomHorizontalFlip(p=g("LR", 0.5), same_on_batch=False))
            if g("UD", 0.0) > 0:  # off by default (behaviour-unsafe)
                tfms.append(K.RandomVerticalFlip(p=g("UD", 0.0), same_on_batch=False))
            # geometric: rotation + scale (zoom) + translation in one affine (position/scale invariance)
            deg, scale, trans = g("degrees", 5.0), g("scale", 0.0), g("translate", 0.0)
            if deg > 0 or scale > 0 or trans > 0:
                tfms.append(K.RandomAffine(
                    degrees=deg,
                    scale=(1.0 - scale, 1.0 + scale) if scale > 0 else None,
                    translate=(trans, trans) if trans > 0 else None,
                    p=0.7, same_on_batch=False))
            if any(g(k, 0.0) > 0 for k in ("brightness", "contrast", "saturation", "hue")):
                tfms.append(K.ColorJitter(
                    brightness=g("brightness", 0.12), contrast=g("contrast", 0.12),
                    saturation=g("saturation", 0.0), hue=g("hue", 0.0), p=0.8, same_on_batch=False))
            if g("blur", 0.0) > 0:
                tfms.append(K.RandomGaussianBlur(kernel_size=(5, 5), sigma=(0.1, 2.0),
                                                 p=g("blur", 0.0), same_on_batch=False))
            if g("grayscale", 0.0) > 0:
                tfms.append(K.RandomGrayscale(p=g("grayscale", 0.0), same_on_batch=False))
            if g("cutout", 0.0) > 0:  # occlusion robustness (random erasing)
                tfms.append(K.RandomErasing(scale=(0.02, 0.12), ratio=(0.3, 3.3),
                                            p=g("cutout", 0.0), same_on_batch=False))
        norm = K.Normalize(mean=torch.tensor(list(mean)), std=torch.tensor(list(std)))
        tfms.append(norm)
        self.pipe = VideoSequential(*tfms, data_format="BCTHW", same_on_frame=True)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, num_images: int) -> torch.Tensor:
        # (N, T*3, H, W) -> (N, 3, T, H, W)
        n, c, h, w = x.shape
        x = x.view(n, num_images, 3, h, w).permute(0, 2, 1, 3, 4).contiguous()
        x = self.pipe(x)
        # back to (N, T*3, H, W)
        x = x.permute(0, 2, 1, 3, 4).contiguous().view(n, num_images * 3, h, w)
        return x
