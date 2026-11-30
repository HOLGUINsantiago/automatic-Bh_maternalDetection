"""Vendored DeepEthogram flow generators (pure nn.Module, no deepethogram deps).

Copied verbatim from deepethogram/flow_generator/models so the framework can run on
torch 2.x without importing the (torch-1.10-pinned) deepethogram package. Only the
optic-flow generator is reused; the classifiers/trainer are reimplemented modernly.
"""

from .MotionNet import MotionNet
from .TinyMotionNet import TinyMotionNet

__all__ = ["MotionNet", "TinyMotionNet", "build_flow_generator", "load_flow_generator"]

# name -> constructor
FLOW_GENERATORS = {
    "MotionNet": MotionNet,
    "TinyMotionNet": TinyMotionNet,
}


def build_flow_generator(name: str, num_images: int, flow_div: float):
    if name not in FLOW_GENERATORS:
        raise KeyError(f"Unknown flow generator '{name}'. Options: {list(FLOW_GENERATORS)}")
    return FLOW_GENERATORS[name](num_images=num_images, flow_div=flow_div)


def load_flow_generator(name: str, num_images: int, flow_div: float, checkpoint_path: str, freeze: bool = True):
    """Build a flow generator and load DeepEthogram-trained weights.

    DEG stores a PyTorch-Lightning checkpoint whose flow-generator params are prefixed with
    ``model.`` (alongside ``criterion.`` params we ignore). We strip the prefix and load.
    """
    import torch

    model = build_flow_generator(name, num_images=num_images, flow_div=flow_div)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    stripped = {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}
    if not stripped:  # fall back to a raw state dict
        stripped = {k: v for k, v in state.items() if not k.startswith("criterion.")}
    missing, unexpected = model.load_state_dict(stripped, strict=False)
    if len(missing) > 0:
        raise RuntimeError(f"Flow generator missing keys when loading {checkpoint_path}: {missing[:6]}...")
    if freeze:
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
    return model
