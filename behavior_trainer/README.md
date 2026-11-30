# behavior_trainer

Elastic training framework for per-frame **multi-label behaviour classification**, built to
replace the ad-hoc scripts + monkey-patches on top of DeepEthogram. Keeps the DEG **two-stream
(RGB + optic flow)** idea and reuses its **trained flow generator**, but on a modern stack with a
**pluggable backbone registry**, **configurable augmentation**, **honest metrics**, and an
**Optuna sweep engine**.

## What is reused from DeepEthogram vs rebuilt
| Reused (vendored/ported) | Rebuilt |
|---|---|
| Flow generator (MotionNet + trained weights) → `models/flow_generator/` | Trainer (Lightning 2.x) |
| Two-stream fusion idea → `models/two_stream.py` | Config system (Hydra) |
| Focal loss + class weighting (+ weight cap) → `losses.py` | Backbone registry (timm 2D + 3D) |
| Honest metrics (mAP/AUROC, val-threshold) → `metrics.py` | Augmentation (kornia, config-driven) |
| DATA format + `SPLITS/*.yaml` (unchanged) | Experiment registry + leaderboard |

## Setup (new env, does not touch `deg`)
```bash
conda env create -f environment.yml      # creates env "behavior" (torch 2.x + timm + lightning 2.x + hydra + optuna)
conda activate behavior
pip install -e .
```

## Usage
```bash
# Milestone 1 — parity baseline (resnet50 two-stream)
python -m behavior_trainer.train

# swap architecture by config only
python -m behavior_trainer.train model=twostream_convnext_tiny
python -m behavior_trainer.train model=twostream_vit_small augmentation=strong

# tweak the recipe
python -m behavior_trainer.train recipe.loss_gamma=2.0 trainer.max_epochs=60

# architecture + hyperparameter sweep (Optuna), then leaderboard
python -m behavior_trainer.train --config-name hpo -m
python -m behavior_trainer.compare
```
Outputs per run (Hydra run dir): TensorBoard logs, best checkpoint (by **val mAP**),
`honest_metrics_per_class.csv` / `honest_metrics_summary.json`. All runs are recorded in
`results/runs.sqlite` for `compare.py`.

## Design principles
- **Honest measurement**: checkpoint selection and reporting use threshold-free **mAP**, plus
  P/R/F1 at **validation-fitted** thresholds (never oracle-on-test).
- **Behaviour-safe augmentation**: coherent across the frame stack (so flow stays valid);
  horizontal flip on, vertical flip off.
- **Elastic**: architectures, augmentation and recipe are independent config groups; sweeps
  compose them.

## Roadmap
- **M1 (now)**: 2D two-stream parity (resnet50 ≈ DEG honest mAP ~0.76) → validates the port.
- **M2**: swap to ConvNeXt-Tiny / ViT-Small via config; sweep leaderboard for Selfgrooming/Build.
- **M3**: 3D/clip backbones (r3d_50, X3D, ConvNeXt3D) via `registry.build_backbone_3d` (two-stream 3D).

## Notes / TODO
- `flow_div` (data config) must match the value used when the flow generator was trained; verify
  against DEG's checkpoint `hyper_parameters` before trusting flow magnitude.
- First milestone gate: `twostream_resnet50` should reproduce the resnet50 honest baseline
  (test mAP ≈ 0.76) before adding new architectures.
