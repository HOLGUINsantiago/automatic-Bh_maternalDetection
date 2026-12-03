#!/bin/bash
# Decode maternal + held-out videos once into JPEG frame caches (CPU only) for V-JEPA fine-tuning.
#   cd ~/santiago/LBN/behavior_trainer && sbatch scripts/dgx/frame_cache.sbatch
#SBATCH --job-name=lbn_frames
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$HOME/santiago/LBN/behavior_trainer"
PY="$HOME/santiago/LBN/env/bin/python"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 USE_TF=0
FR="$HOME/santiago/LBN/frames"
$PY -m behavior_trainer.frame_cache --data maternal_dgx --out "$FR/maternal_256" --procs 32
$PY -m behavior_trainer.frame_cache --data heldout_dgx --out "$FR/heldout_256" --procs 32
du -sh "$FR"/*
