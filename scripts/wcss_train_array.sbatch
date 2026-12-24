#!/bin/bash
#SBATCH --job-name=brats-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:hopper:1
#SBATCH --time=24:00:00
#SBATCH --no-requeue

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
campaign=${1:?Campaign path required}
mode=${2:?Mode required}
context=${3:?2.5D context required}
batch25=${4:?2.5D batch size required}
batch3=${5:?3D batch size required}
epochs=${6:?Epoch count required}
patch_size=${7:?3D patch size required}
patch_stride=${8:?3D patch stride required}
empty_frac=${9:?Empty fraction required}
task=${SLURM_ARRAY_TASK_ID:?Invoke through a Slurm array}
IFS=$'\t' read -r seed model < <(sed -n "$((task + 1))p" "$campaign/plan.tsv")
[[ "$seed" =~ ^[0-9]+$ && "$model" =~ ^(unet|attention_unet|unetplusplus)(25d|3d)$ ]] || exit 2
export WCSS_RUN_DIR="$campaign/runs/$model/seed-$seed"
args=("training.epochs=$epochs" "data.empty_frac=$empty_frac")
if [[ "$model" == *25d ]]; then
    args+=("data.context_slices=$context" "training.batch_size=$batch25")
else
    args+=("training.batch_size=$batch3" "data.patch_size=[$patch_size,$patch_size,$patch_size]" "data.patch_stride=[$patch_stride,$patch_stride,$patch_stride]")
fi
exec bash scripts/wcss_train.sbatch "$model" "$seed" "$mode" "${args[@]}"
