#!/bin/bash
# Champion + V-JEPA fusions: late (val-weighted average) and joint temporal head on [champion | V-JEPA].
#   RUN=vjepa2l_ft_e4 sbatch --dependency=afterok:<export job> scripts/dgx/fusion.sbatch
#SBATCH --job-name=lbn_fusion
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "$HOME/santiago/LBN/behavior_trainer"
PY="$HOME/santiago/LBN/env/bin/python"
export USE_TF=0 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
RUN=${RUN:-vjepa2l_ft_e4}

joint_head () {   # $1 = V-JEPA feature cache (stage-1 input) -> CAT_champ_$1 + SEQ_CAT_champ_$1
    local V=$1 C=CAT_champ_$1
    $PY -m behavior_trainer.fusion concat r2plus1d_versatile "$V" --out "$C" --heldout heldout_champion "${V}_heldout"
    $PY -m behavior_trainer.train_temporal --config-name config_temporal feat_name="$C" num_workers=8 \
        +modality_split=10 +modality_drop=0.3
    local CK=$(ls -t results/checkpoints/temporal_${C}_transformer/best-*.ckpt | head -1)
    $PY -m behavior_trainer.apply_temporal src_feat="$C" out_feat="SEQ_$C" ckpt="$CK"
    $PY -m behavior_trainer.apply_temporal src_feat="${C}_heldout" out_feat="SEQ_${C}_heldout" ckpt="$CK"
}

echo "== late fusion"
$PY -m behavior_trainer.fusion late SEQ_r2plus1d_versatile "SEQ_$RUN" --out "FUSE_champ_$RUN" \
    --heldout SEQ_heldout_champion "SEQ_${RUN}_heldout"

echo "== joint heads"
joint_head "$RUN"
joint_head vjepa2l_256

echo "== comparison"
$PY -m behavior_trainer.compare_caches SEQ_r2plus1d_versatile:test "SEQ_$RUN:test" "FUSE_champ_$RUN:test" \
    "SEQ_CAT_champ_$RUN:test" SEQ_CAT_champ_vjepa2l_256:test --out "results/compare_fusion_${RUN}_test.md"
$PY -m behavior_trainer.compare_caches SEQ_heldout_champion:all "SEQ_${RUN}_heldout:all" "FUSE_champ_${RUN}_heldout:all" \
    "SEQ_CAT_champ_${RUN}_heldout:all" SEQ_CAT_champ_vjepa2l_256_heldout:all --out "results/compare_fusion_${RUN}_heldout.md"
for S in "FUSE_champ_$RUN" "SEQ_CAT_champ_$RUN"; do
    $PY -m behavior_trainer.condition_bias --sets "$S:test" "${S}_heldout:all"
    for f in report.md summary.csv per_video.csv; do
        mv "results/condition_bias_${f}" "results/condition_bias_${f%.*}_${S}.${f##*.}"
    done
done
echo "== done"
