"""Hidden two-stream network (RGB + generated optic flow), ported from DeepEthogram.

The frozen vendored flow generator turns a stack of RGB frames into optic flow on the fly.
A spatial backbone classifies the middle RGB frame; a flow backbone classifies the stacked
flow; their logits are fused by a weighted average (flow up-weighted, per the HTS paper).

Reference: deepethogram/feature_extractor/models/hidden_two_stream.py (Viewer, HiddenTwoStream).
"""

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from .registry import build_backbone
from .flow_generator import load_flow_generator, build_flow_generator


class Viewer(nn.Module):
    """Extract the middle (or causal-last) RGB frame from a channel-stacked clip.

    Input (N, num_images*3, H, W) -> (N, 3, H, W).
    """

    def __init__(self, num_images: int, label_location: str = "middle"):
        super().__init__()
        if label_location == "middle":
            self.start = int(num_images / 2) * 3
        elif label_location == "causal":
            self.start = int(num_images * 3 - 3)
        else:
            raise ValueError(label_location)
        self.end = self.start + 3

    def forward(self, x):
        return x[:, self.start:self.end, :, :]


class AverageFusion(nn.Module):
    """Weighted average of spatial and flow logits (flow up-weighted by ``flow_weight``)."""

    def __init__(self, flow_weight: float = 1.5):
        super().__init__()
        self.flow_weight = float(flow_weight)

    def forward(self, spatial_logits, flow_logits):
        return (spatial_logits + self.flow_weight * flow_logits) / (1.0 + self.flow_weight)


class HiddenTwoStream(nn.Module):
    def __init__(self, flow_generator: nn.Module, spatial_backbone: nn.Module,
                 flow_backbone: nn.Module, fusion: nn.Module, num_images: int = 11,
                 label_location: str = "middle", return_features: bool = False):
        super().__init__()
        self.flow_generator = flow_generator
        self.spatial_backbone = spatial_backbone
        self.flow_backbone = flow_backbone
        self.fusion = fusion
        self.viewer = Viewer(num_images, label_location)
        self.return_features = return_features
        # flow generator always frozen during classifier training
        self.flow_generator.eval()
        for p in self.flow_generator.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        self.flow_generator.eval()  # keep BN/dropout of flow gen frozen
        return self

    def forward(self, batch):
        with torch.no_grad():
            flows = self.flow_generator(batch)
        flow = flows[0] if isinstance(flows, (list, tuple)) else flows
        rgb = self.viewer(batch)
        spatial_logits = self.spatial_backbone(rgb)
        flow_logits = self.flow_backbone(flow)
        return self.fusion(spatial_logits, flow_logits)


def build_two_stream(backbone: str, num_classes: int, num_flows: int = 10,
                     flow_generator_name: str = "MotionNet",
                     flow_checkpoint: Optional[str] = None, flow_div: float = 10.0,
                     pretrained: bool = True, drop_rate: float = 0.25,
                     flow_weight: float = 1.5, pos: Optional[np.ndarray] = None,
                     neg: Optional[np.ndarray] = None) -> HiddenTwoStream:
    """Assemble a two-stream model with any registered 2D backbone.

    spatial stream: in_chans=3 (RGB); flow stream: in_chans=num_flows*2 (stacked flow).
    ``pos``/``neg`` bias-initialise the classifier heads toward the class prior.
    """
    num_images = num_flows + 1
    if flow_checkpoint:
        flow_generator = load_flow_generator(flow_generator_name, num_images, flow_div, flow_checkpoint, freeze=True)
    else:
        flow_generator = build_flow_generator(flow_generator_name, num_images, flow_div)

    spatial = build_backbone(backbone, in_chans=3, num_classes=num_classes,
                             pretrained=pretrained, drop_rate=drop_rate)
    flow = build_backbone(backbone, in_chans=num_flows * 2, num_classes=num_classes,
                          pretrained=pretrained, drop_rate=drop_rate)

    if pos is not None and neg is not None:
        _init_head_bias(spatial, pos, neg)
        _init_head_bias(flow, pos, neg)

    fusion = AverageFusion(flow_weight=flow_weight)
    return HiddenTwoStream(flow_generator, spatial, flow, fusion, num_images=num_images)


def _init_head_bias(model: nn.Module, pos: np.ndarray, neg: np.ndarray):
    """Set the final Linear bias to log(pos/neg) so training starts near the class prior."""
    with torch.no_grad():
        bias = np.nan_to_num(np.log(np.asarray(pos) / np.asarray(neg)), neginf=0.0, posinf=1.0)
        bias_t = torch.from_numpy(bias).float()
        last_linear = None
        for m in model.modules():
            if isinstance(m, nn.Linear):
                last_linear = m
        if last_linear is not None and last_linear.bias is not None and last_linear.bias.shape == bias_t.shape:
            last_linear.bias.copy_(bias_t)
