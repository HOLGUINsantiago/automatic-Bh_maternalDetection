"""Pluggable backbone registry.

A backbone maps an image tensor (N, C, H, W) -> class logits (N, num_classes). ``in_chans``
lets the same architecture serve the RGB stream (3) and the flow stream (num_flows*2). timm
handles the multi-channel stem inflation natively, which is exactly what the two-stream needs.

2D families (timm): resnet50, convnext_tiny/small, vit_small_patch16_224, deit3_small_patch16_224, ...
3D/clip families (torchvision.models.video): see ``build_backbone_3d`` (later milestone).
"""

from typing import List

import torch.nn as nn


def list_backbones(filter: str = "convnext") -> List[str]:
    import timm
    return timm.list_models(f"*{filter}*")


def build_backbone(name: str, in_chans: int = 3, num_classes: int = 10,
                   pretrained: bool = True, drop_rate: float = 0.25, **kwargs) -> nn.Module:
    """Build a 2D backbone that outputs (N, num_classes) logits.

    Uses timm so `in_chans` (e.g. 20 for the flow stream) inflates the stem from pretrained
    RGB weights automatically. Raises a clear error if timm/model is unavailable.
    """
    try:
        import timm
    except ImportError as e:  # pragma: no cover
        raise ImportError("timm is required for the backbone registry (pip install timm)") from e

    model = timm.create_model(
        name, pretrained=pretrained, in_chans=in_chans,
        num_classes=num_classes, drop_rate=drop_rate, **kwargs,
    )
    return model


TORCHVISION_3D = {"r3d_18", "r2plus1d_18", "mc3_18", "s3d", "swin3d_t", "swin3d_s", "swin3d_b",
                  "mvit_v1_b", "mvit_v2_s"}


def build_backbone_3d(name: str, in_chans: int = 3, num_classes: int = 10,
                      pretrained: bool = True, **kwargs) -> nn.Module:
    """Clip/temporal backbone that maps a clip (N, C, T, H, W) -> logits (N, num_classes).

    Sources:
      - torchvision.models.video (no extra install): r3d_18, r2plus1d_18, mc3_18, s3d, swin3d_*, mvit_*.
        Kinetics-400 pretrained (weights='DEFAULT'), which transfers well to behaviour clips.
      - pytorchvideo (optional): slow_r50 == a true ResNet50-3D (I3D). Install with
        `pip install --no-deps pytorchvideo fvcore iopath` so it does NOT downgrade torch.

    For in_chans != 3 (e.g. a flow-3D stream) the stem conv is inflated by averaging the RGB
    kernel across channels and replicating — same trick DEG uses for the 2D flow stream.
    """
    import torch

    if name.startswith("slow_") or name.startswith("x3d") or name.startswith("slowfast"):
        try:
            import pytorchvideo.models.hub as hub
        except ImportError as e:  # pragma: no cover
            raise ImportError(f"'{name}' needs pytorchvideo (pip install --no-deps pytorchvideo fvcore iopath)") from e
        model = getattr(hub, name)(pretrained=pretrained)
        # ResNetBasicHead uses a FIXED AvgPool3d(8,7,7) tuned for 256px/8-frame clips -> rigid.
        # Swap it for adaptive pooling (works at our 224px/11-frame clips) and set num_classes.
        head = model.blocks[-1]
        if hasattr(head, "pool") and head.pool is not None:
            head.pool = nn.AdaptiveAvgPool3d(1)
        if hasattr(head, "proj") and isinstance(head.proj, nn.Linear):
            head.proj = nn.Linear(head.proj.in_features, num_classes)
        return model

    import torchvision.models.video as tv
    if not hasattr(tv, name):
        raise KeyError(f"Unknown 3D backbone '{name}'. torchvision options: {sorted(TORCHVISION_3D)}; "
                       f"pytorchvideo: slow_r50, x3d_s, x3d_m, ...")
    model = getattr(tv, name)(weights="DEFAULT" if pretrained else None)

    if in_chans != 3 and hasattr(model, "stem"):
        stem = model.stem[0]
        w = stem.weight.data
        new = nn.Conv3d(in_chans, w.shape[0], kernel_size=stem.kernel_size, stride=stem.stride,
                        padding=stem.padding, bias=stem.bias is not None)
        with torch.no_grad():
            new.weight.copy_(w.mean(dim=1, keepdim=True).repeat(1, in_chans, 1, 1, 1))
        model.stem[0] = new

    if hasattr(model, "fc"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif hasattr(model, "head"):  # mvit/swin
        _replace_head_3d(model, num_classes)
    return model


def _replace_head_3d(model, num_classes: int):
    import torch.nn as nn
    for attr in ("fc", "head", "proj", "blocks"):
        if hasattr(model, attr):
            head = getattr(model, attr)
            if isinstance(head, nn.Linear):
                setattr(model, attr, nn.Linear(head.in_features, num_classes))
                return
    # pytorchvideo nets: last block's proj is the classifier
    try:
        proj = model.blocks[-1].proj
        model.blocks[-1].proj = nn.Linear(proj.in_features, num_classes)
    except Exception:
        pass
