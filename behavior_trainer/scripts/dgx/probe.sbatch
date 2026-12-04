#!/bin/bash
# Phase A of the backbone benchmark: frozen backbone + attentive probe, same recipe for every model.
#   RUN=probe_v21g384 MODEL=v21:vjepa2_1_vit_giant_384 RES=384 sbatch scripts/dgx/probe.sbatch
# Up to 12 epochs with early stopping (patience 3) so larger backbones can converge; same for all.
# Ranking = clip mAP on val (selection) and on test / C4 held-out (results/checkpoints/<RUN>/eval.json).
# The winners go to phase B (scripts/dgx/vjepa_finetune.sbatch with MODEL/RES and EXTRA="--unfreeze N").
#SBATCH --job-name=lbn_probe
#SBATCH --partition=gpu,besteffort   # whichever starts first (besteffort: no 2-GPU cap, but preemptible -> requeue)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "$HOME/santiago/LBN/behavior_trainer"
: "${RUN:?}" "${MODEL:?}" "${RES:?}"
export HF_HOME="$HOME/santiago/LBN/hf_cache" HF_HUB_OFFLINE=1 USE_TF=0 USE_FLAX=0 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
FR="$HOME/santiago/LBN/frames"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$HOME/santiago/LBN/env/bin/python" -m behavior_trainer.finetune_vjepa train --model "$MODEL" --run "$RUN" \
    --cache "$FR/maternal_$RES" --heldout-cache "$FR/heldout_$RES" --unfreeze 0 --epochs "${EPOCHS:-12}" --patience "${PATIENCE:-3}" \
    --batch-size 32 --head-lr 1e-3 --workers 28 --eval-after
