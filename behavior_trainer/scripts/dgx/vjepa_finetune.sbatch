#!/bin/bash
# Fine-tune V-JEPA 2 ViT-L -> export features -> temporal head -> comparison + LBN/CONT bias.
#   cd ~/santiago/LBN/behavior_trainer && sbatch scripts/dgx/vjepa_finetune.sbatch
#   RUN=vjepa2l_ft_u24 EXTRA="--unfreeze 24" sbatch scripts/dgx/vjepa_finetune.sbatch   # variants
#   RUN=vjepa2l_ft_e4 SKIP_TRAIN=1 sbatch ...   # export etc. from an existing results/checkpoints/<RUN>/best.pt
# Needs the frame caches of scripts/dgx/frame_cache.sbatch.
#SBATCH --job-name=lbn_vjepa_ft
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "$HOME/santiago/LBN/behavior_trainer"
PY="$HOME/santiago/LBN/env/bin/python"
export HF_HOME="$HOME/santiago/LBN/hf_cache" HF_HUB_OFFLINE=1 USE_TF=0 USE_FLAX=0 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
FR="$HOME/santiago/LBN/frames"
RUN=${RUN:-vjepa2l_ft}
EXTRA=${EXTRA:-}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ -z "${SKIP_TRAIN:-}" ]; then
    echo "== finetune $RUN $EXTRA"
    $PY -m behavior_trainer.finetune_vjepa train --cache "$FR/maternal_256" --run "$RUN" --workers 28 $EXTRA
fi

echo "== export"
$PY -m behavior_trainer.finetune_vjepa export --cache "$FR/maternal_256" --heldout-cache "$FR/heldout_256" \
    --run "$RUN" --workers 28 --batch-size 64

echo "== temporal head"
$PY -m behavior_trainer.train_temporal --config-name config_temporal feat_name="$RUN" num_workers=8
CKPT=$(ls -t results/checkpoints/temporal_${RUN}_transformer/best-*.ckpt | head -1)
echo "best temporal checkpoint: $CKPT"
$PY -m behavior_trainer.apply_temporal src_feat="$RUN" out_feat="SEQ_$RUN" ckpt="$CKPT"
$PY -m behavior_trainer.apply_temporal src_feat="${RUN}_heldout" out_feat="SEQ_${RUN}_heldout" ckpt="$CKPT"

echo "== comparison"
$PY -m behavior_trainer.compare_caches SEQ_r2plus1d_versatile:test SEQ_vjepa2l_256:test "STAGE1_$RUN:test" "SEQ_$RUN:test" \
    SEQ_heldout_champion:all SEQ_vjepa2l_256_heldout:all "STAGE1_${RUN}_heldout:all" "SEQ_${RUN}_heldout:all" \
    --out "results/compare_${RUN}.md"
$PY -m behavior_trainer.condition_bias --sets "SEQ_$RUN:test" "SEQ_${RUN}_heldout:all"
for f in report.md summary.csv per_video.csv; do
    ext=${f##*.}; base=${f%.*}
    mv "results/condition_bias_${f}" "results/condition_bias_${base}_${RUN}.${ext}"
done
echo "== done"
