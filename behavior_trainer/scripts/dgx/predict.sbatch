#!/bin/bash
# Predict ethograms for new (unlabelled) videos with the fine-tuned V-JEPA model.
#   cd ~/santiago/LBN/behavior_trainer
#   VIDEOS=~/santiago/LBN/videos_nuevos OUT=~/santiago/LBN/predictions/cohorte5 sbatch scripts/dgx/predict.sbatch
# VIDEOS: folder(s) or files (searched recursively for .mp4/.avi/.mov/.mkv). Resumable: videos already
# predicted in OUT are skipped; re-thresholding only (e.g. THRESHOLDS=auto) takes seconds.
# Output: OUT/summary.csv (+ per-video *_predictions.csv / *_probs.csv) -- see predict.py docstring.
#SBATCH --job-name=lbn_predict
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "$HOME/santiago/LBN/behavior_trainer"
: "${VIDEOS:?set VIDEOS=<folder or files>}" "${OUT:?set OUT=<output folder>}"
export HF_HOME="$HOME/santiago/LBN/hf_cache" HF_HUB_OFFLINE=1 USE_TF=0 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
"$HOME/santiago/LBN/env/bin/python" -m behavior_trainer.predict --engine vjepa --videos $VIDEOS --out "$OUT" \
    --thresholds "${THRESHOLDS:-val}" --batch-size 32
