#!/bin/bash
#SBATCH --job-name=brats-finalize
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --no-requeue

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
: "${BRATS_WORK:?Set BRATS_WORK}"
campaign=${1:?Campaign path required}
publish=${2:-no}
task=${SLURM_ARRAY_TASK_ID:?Invoke through a Slurm array}
IFS=$'\t' read -r seed model < <(sed -n "$((task + 1))p" "$campaign/plan.tsv")
[[ "$seed" =~ ^[0-9]+$ && "$model" =~ ^(unet|attention_unet|unetplusplus)(25d|3d)$ ]] || exit 2
run="$campaign/runs/$model/seed-$seed"
[[ -d "$run" ]] || { echo "Missing run $run" >&2; exit 1; }
exec 9>"$run/.train.lock"
flock -n 9 || { echo "Training still active: $run" >&2; exit 1; }
args=()
if [[ "$publish" == yes ]]; then args+=(--publish-pr); fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "$BRATS_WORK/venv/bin/python" -u -m src.utils.wcss_artifacts finalize \
    --run-dir "$run" --archive "$campaign/archives/run_${seed}_${model}.zip" "${args[@]}"
