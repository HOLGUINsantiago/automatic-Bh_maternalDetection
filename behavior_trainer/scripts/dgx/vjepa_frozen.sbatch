#!/bin/bash
# Frozen V-JEPA 2 ViT-L features -> temporal Transformer head -> comparison with the champion.
#   cd ~/santiago/LBN/behavior_trainer && sbatch scripts/dgx/vjepa_frozen.sbatch
# Resumable: re-submitting skips videos whose features already exist.
#SBATCH --job-name=lbn_vjepa
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "$HOME/santiago/LBN/behavior_trainer"
PY="$HOME/santiago/LBN/env/bin/python"
export HF_HOME="$HOME/santiago/LBN/hf_cache" USE_TF=0 USE_FLAX=0 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
FEAT=${FEAT:-vjepa2l_256}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "== extract"
$PY -m behavior_trainer.extract_vjepa --data maternal_dgx --out-name "$FEAT" --workers 28 --batch-size 32
$PY -m behavior_trainer.extract_vjepa --data heldout_dgx --out-name "${FEAT}_heldout" --workers 28 --batch-size 32

echo "== temporal head"
$PY -m behavior_trainer.train_temporal --config-name config_temporal feat_name="$FEAT" num_workers=8
CKPT=$(ls -t results/checkpoints/temporal_${FEAT}_transformer/best-*.ckpt | head -1)
echo "best checkpoint: $CKPT"
$PY -m behavior_trainer.apply_temporal src_feat="$FEAT" out_feat="SEQ_$FEAT" ckpt="$CKPT"
$PY -m behavior_trainer.apply_temporal src_feat="${FEAT}_heldout" out_feat="SEQ_${FEAT}_heldout" ckpt="$CKPT"

echo "== comparison"
$PY -m behavior_trainer.compare_caches SEQ_r2plus1d_versatile:test SEQ_dinov2b_224:test "SEQ_$FEAT:test" \
    SEQ_heldout_champion:all SEQ_dinov2b_224_heldout:all "SEQ_${FEAT}_heldout:all" --out "results/compare_${FEAT}.md"
$PY -m behavior_trainer.condition_bias --sets "SEQ_$FEAT:test" "SEQ_${FEAT}_heldout:all"
mv results/condition_bias_report.md "results/condition_bias_report_${FEAT}.md"
mv results/condition_bias_summary.csv "results/condition_bias_summary_${FEAT}.csv"
mv results/condition_bias_per_video.csv "results/condition_bias_per_video_${FEAT}.csv"
echo "== done"
