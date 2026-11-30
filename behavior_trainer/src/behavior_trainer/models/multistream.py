"""Configurable multi-stream classifier (generalises the two-stream to N streams).

Each stream consumes a view of the same input clip and outputs class logits; logits are fused
by a weighted average. Supported stream types (all derived from the single stacked clip, so the
dataset needs no changes):

  spatial2d : middle RGB frame            (N,3,H,W)      -> 2D backbone (timm)
  flow2d    : stacked optic flow          (N,2*F,H,W)    -> 2D backbone (in_chans=2F)
  rgb3d     : full RGB clip               (N,3,T,H,W)    -> 3D backbone (torchvision/pytorchvideo)
  flow3d    : optic flow as a clip        (N,2,F,H,W)    -> 3D backbone (in_chans=2)

Examples:
  two-stream (parity)      : [spatial2d(resnet50), flow2d(resnet50)]
  3D-only                  : [rgb3d(r2plus1d_18)]
  three-stream (user idea) : [spatial2d(resnet50), flow2d(resnet50), rgb3d(r2plus1d_18)]

Ablation is the whole point: compare honest mAP (esp. Selfgrooming/Build) across these configs.
"""

from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn

from .registry import build_backbone, build_backbone_3d
from .two_stream import Viewer, _init_head_bias
from .flow_generator import load_flow_generator, build_flow_generator


class MultiStreamNet(nn.Module):
    def __init__(self, flow_generator: nn.Module, streams: nn.ModuleList, stream_specs: List[dict],
                 num_images: int, num_flows: int, label_location: str = "middle"):
        super().__init__()
        self.streams = streams
        self.specs = stream_specs
        self.num_images = num_images
        self.num_flows = num_flows
        self.viewer = Viewer(num_images, label_location)
        self.weights = [float(s.get("weight", 1.0)) for s in stream_specs]
        self._needs_flow = any(s["type"] in ("flow2d", "flow3d") for s in stream_specs)
        # only keep the (frozen) flow generator if a flow stream actually uses it -> saves VRAM
        self.flow_generator = flow_generator if self._needs_flow else None
        if self.flow_generator is not None:
            self.flow_generator.eval()
            for p in self.flow_generator.parameters():
                p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.flow_generator is not None:
            self.flow_generator.eval()
        return self

    def _view(self, stype: str, batch: torch.Tensor, flow: Optional[torch.Tensor]) -> torch.Tensor:
        n, _, h, w = batch.shape
        if stype == "spatial2d":
            return self.viewer(batch)                                   # (N,3,H,W)
        if stype == "rgb3d":
            return batch.view(n, self.num_images, 3, h, w).permute(0, 2, 1, 3, 4).contiguous()  # (N,3,T,H,W)
        if stype == "flow2d":
            return flow                                                 # (N,2F,H,W)
        if stype == "flow3d":
            return flow.view(n, self.num_flows, 2, h, w).permute(0, 2, 1, 3, 4).contiguous()    # (N,2,F,H,W)
        raise ValueError(stype)

    def forward(self, batch):
        flow = None
        if self._needs_flow:
            with torch.no_grad():
                flows = self.flow_generator(batch)
            flow = flows[0] if isinstance(flows, (list, tuple)) else flows
        total, wsum = 0.0, 0.0
        for spec, stream, w in zip(self.specs, self.streams, self.weights):
            x = self._view(spec["type"], batch, flow)
            total = total + w * stream(x)
            wsum += w
        return total / wsum


def build_multistream(streams: List[dict], num_classes: int, num_flows: int = 10,
                      flow_generator_name: str = "MotionNet", flow_checkpoint: Optional[str] = None,
                      flow_div: float = 10.0, pretrained: bool = True, drop_rate: float = 0.25,
                      pos: Optional[np.ndarray] = None, neg: Optional[np.ndarray] = None) -> MultiStreamNet:
    num_images = num_flows + 1
    needs_flow = any(s["type"] in ("flow2d", "flow3d") for s in streams)
    flow_generator = None
    if needs_flow:
        if flow_checkpoint:
            flow_generator = load_flow_generator(flow_generator_name, num_images, flow_div, flow_checkpoint, freeze=True)
        else:
            flow_generator = build_flow_generator(flow_generator_name, num_images, flow_div)

    built = []
    for s in streams:
        stype, backbone = s["type"], s["backbone"]
        if stype == "spatial2d":
            m = build_backbone(backbone, in_chans=3, num_classes=num_classes, pretrained=pretrained, drop_rate=drop_rate)
        elif stype == "flow2d":
            m = build_backbone(backbone, in_chans=2 * num_flows, num_classes=num_classes, pretrained=pretrained, drop_rate=drop_rate)
        elif stype == "rgb3d":
            m = build_backbone_3d(backbone, in_chans=3, num_classes=num_classes, pretrained=pretrained)
        elif stype == "flow3d":
            m = build_backbone_3d(backbone, in_chans=2, num_classes=num_classes, pretrained=pretrained)
        else:
            raise ValueError(f"unknown stream type: {stype}")
        if pos is not None and neg is not None:
            _init_head_bias(m, pos, neg)
        built.append(m)

    return MultiStreamNet(flow_generator, nn.ModuleList(built), list(streams),
                          num_images=num_images, num_flows=num_flows)
