"""behavior_trainer: elastic training framework for per-frame multi-label behaviour classification.

Reuses the DeepEthogram two-stream (RGB + optic-flow) idea and its trained flow generator,
but on a modern stack (torch 2.x, Lightning 2.x, Hydra) with a pluggable backbone registry
(timm 2D + torchvision/pytorchvideo 3D), configurable augmentation, and an Optuna sweep engine.
"""

__version__ = "0.1.0"
