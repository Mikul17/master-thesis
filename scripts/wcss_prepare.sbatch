#!/bin/bash
#SBATCH --job-name=brats-prepare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --no-requeue

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
: "${BRATS_WORK:?Set BRATS_WORK}"
mode=${1:?Expected smoke or full}
patch_size=${2:-96}
patch_stride=${3:-$patch_size}
case "$mode" in
    smoke) args=(--limit 8) ;;
    full) args=() ;;
    *) exit 2 ;;
esac
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
"$BRATS_WORK/venv/bin/python" -u -m src.utils.wcss_prepare \
    --data-root "$BRATS_WORK/raw/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData" \
    --cache-dir "$BRATS_WORK/cache" --workers 3 --workspace "$BRATS_WORK" \
    --patch-size "$patch_size" "$patch_size" "$patch_size" \
    --patch-stride "$patch_stride" "$patch_stride" "$patch_stride" \
    --budget-gb "${WCSS_DISK_BUDGET_GB:-300}" --reserve-gb "${WCSS_DISK_RESERVE_GB:-40}" "${args[@]}"
