#!/bin/bash
#SBATCH --job-name=brats
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:hopper:1
#SBATCH --no-requeue

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
: "${BRATS_WORK:?Export BRATS_WORK as the absolute path to your persistent project storage}"
model=${1:?Usage: wcss_train.sbatch MODEL SEED smoke|full}
seed=${2:?Specify the training seed}
mode=${3:?Specify smoke or full}
shift 3  # remaining arguments are Hydra overrides
case "$model" in
    unet2d|attention_unet2d|unetplusplus2d|unet25d|attention_unet25d|unetplusplus25d|unet3d|attention_unet3d|unetplusplus3d) ;;
    *) echo "Unsupported model: $model" >&2; exit 2 ;;
esac
[[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid seed: $seed" >&2; exit 2; }
case "$mode" in
    smoke) args=(training=default training.epochs=1 data.limit_cases=8) ;;
    full)  args=(training=default) ;;
    *) echo "Expected smoke or full" >&2; exit 2 ;;
esac

python_bin="$BRATS_WORK/venv/bin/python"
data_dir="$BRATS_WORK/raw/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
# A resubmission reuses the same checkpoints; only one writer may own them.
run="$BRATS_WORK/runs/$model/seed-$seed/$mode"
if [[ "$model" == *25d ]]; then
    context=17
    for arg in "$@"; do
        if [[ "$arg" =~ ^data\.context_slices=([0-9]+)$ ]]; then
            context=${BASH_REMATCH[1]}
        fi
    done
    [[ "$context" =~ ^[1-9][0-9]*$ ]] && ((context % 2 == 1)) || {
        echo "2.5D context_slices must be a positive odd integer" >&2
        exit 2
    }
    run="$run/context-$context"
fi
run=${WCSS_RUN_DIR:-$run}
mkdir -p "$run"
exec 9>"$run/.train.lock"
flock -n 9 || { echo "Training already active in $run" >&2; exit 1; }
# A previous successful task can be finalized/re-published without retraining.
if [[ -f "$run/.training-complete" ]]; then
    echo "Training already completed: $run"
    exit 0
fi
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg
export TQDM_DISABLE=1
"$python_bin" - "$data_dir" "$mode" <<'PY'
import sys
import torch
from src.data.cases import list_cases

if not torch.cuda.is_available():
    raise SystemExit(f"CUDA unavailable with PyTorch {torch.__version__} (build CUDA {torch.version.cuda}).")
print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}", flush=True)
count = len(list_cases(sys.argv[1]))
if sys.argv[2] == "full" and count != 1251:
    raise SystemExit(f"Expected 1251 complete training scans, found {count} in {sys.argv[1]}")
if count < 8:
    raise SystemExit(f"The smoke test needs 8 complete training scans, found {count}")
PY

"$python_bin" -u main.py "${args[@]}" "model=$model" "seed=$seed" device=cuda \
    "run_name=${model}_${seed}_${mode}" "data.root=\"$data_dir\"" "data.cache_dir=\"$BRATS_WORK/cache\"" \
    hydra.job.chdir=false "hydra.run.dir=\"$run\"" reporting.in_place=true \
    ++training.save_every=1 "training.num_workers=${WCSS_NUM_WORKERS:-3}" reporting.publish_pr=false "$@"
# The Python process and Hydra's log handler have closed before finalization.
touch "$run/.training-complete"
