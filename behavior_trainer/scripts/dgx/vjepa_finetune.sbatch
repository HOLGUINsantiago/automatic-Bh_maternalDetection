#!/bin/bash
# Fine-tune a V-JEPA backbone -> export features -> temporal heads -> bout post-processing -> comparison + LBN/CONT bias.
#   cd ~/santiago/LBN/behavior_trainer && sbatch scripts/dgx/vjepa_finetune.sbatch            # V-JEPA 2-L-256 (e4 recipe)
#   RUN=vjepa21l384_ft MODEL=v21:vjepa2_1_vit_large_384 RES=384 sbatch scripts/dgx/vjepa_finetune.sbatch
#   RUN=vjepa2l_ft_u24 EXTRA="--unfreeze 24" sbatch scripts/dgx/vjepa_finetune.sbatch          # variants
#   RUN=vjepa2l_ft_e4 SKIP_TRAIN=1 SKIP_EXPORT=1 HEADS="mamba bigru" sbatch ...                # only new heads
# MODEL: HF id (facebook/vjepa2-...) or v21:<hub name> (V-JEPA 2.1, official repo + weights).
# RES: frame-cache resolution (frames/maternal_$RES, heldout_$RES from scripts/dgx/frame_cache.sbatch).
# HEADS: temporal heads to train on the exported features (transformer | mstcn | bigru | mamba). The transformer
#   output keeps the historical name SEQ_<RUN>; the others are SEQ_<RUN>_<head>.
#SBATCH --job-name=lbn_vjepa_ft
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "$HOME/santiago/LBN/behavior_trainer"
PY="$HOME/santiago/LBN/env/bin/python"
export HF_HOME="$HOME/santiago/LBN/hf_cache" HF_HUB_OFFLINE=1 USE_TF=0 USE_FLAX=0 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
FR="$HOME/santiago/LBN/frames"
RUN=${RUN:-vjepa2l_ft}
MODEL=${MODEL:-facebook/vjepa2-vitl-fpc64-256}
RES=${RES:-256}
HEADS=${HEADS:-transformer mstcn bigru mamba}
EXTRA=${EXTRA:-}
THR=results/vjepa_ft_thresholds.json          # 0.5 + train priors: head-independent
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ -z "${SKIP_TRAIN:-}" ]; then
    echo "== finetune $RUN ($MODEL, $RES px) $EXTRA"
    $PY -m behavior_trainer.finetune_vjepa train --model "$MODEL" --cache "$FR/maternal_$RES" \
        --heldout-cache "$FR/heldout_$RES" --run "$RUN" --workers 28 --eval-after $EXTRA
fi

if [ -z "${SKIP_EXPORT:-}" ]; then
    echo "== export"
    $PY -m behavior_trainer.finetune_vjepa export --cache "$FR/maternal_$RES" --heldout-cache "$FR/heldout_$RES" \
        --run "$RUN" --workers 28 --batch-size 64
fi

SETS=("STAGE1_$RUN:test")
HSETS=("STAGE1_${RUN}_heldout:all")
for H in $HEADS; do
    SEQ="SEQ_${RUN}_$H"; [ "$H" = transformer ] && SEQ="SEQ_$RUN"
    echo "== temporal head $H -> $SEQ"
    # ~temporal.kwargs: use the head's defaults (temporal_head.HEAD_KWARGS), which apply_temporal rebuilds
    $PY -m behavior_trainer.train_temporal --config-name config_temporal feat_name="$RUN" num_workers=8 \
        "~temporal.kwargs" temporal.kind="$H"
    CKPT=$(ls -t results/checkpoints/temporal_${RUN}_$H/best-*.ckpt | head -1)
    echo "best temporal checkpoint: $CKPT"
    $PY -m behavior_trainer.apply_temporal src_feat="$RUN" out_feat="$SEQ" ckpt="$CKPT" kind="$H"
    $PY -m behavior_trainer.apply_temporal src_feat="${RUN}_heldout" out_feat="${SEQ}_heldout" ckpt="$CKPT" kind="$H"
    $PY -m behavior_trainer.postprocess fit "$SEQ" --thresholds-file "$THR" --out "results/postprocess_${RUN}_$H.json"
    $PY -m behavior_trainer.condition_bias --sets "$SEQ:test" "${SEQ}_heldout:all" --thresholds-file "$THR" \
        --postprocess "results/postprocess_${RUN}_$H.json" --tag "${RUN}_$H"
    SETS+=("$SEQ:test"); HSETS+=("${SEQ}_heldout:all")
done

echo "== comparison (reference: deployed SEQ_vjepa2l_ft_e4)"
$PY -m behavior_trainer.compare_caches SEQ_vjepa2l_ft_e4:test "${SETS[@]}" SEQ_vjepa2l_ft_e4_heldout:all "${HSETS[@]}" \
    --out "results/compare_${RUN}_heads.md"
echo "== done"
