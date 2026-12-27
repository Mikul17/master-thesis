#!/bin/bash
set -euo pipefail
shopt -s inherit_errexit
cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage() {
    cat <<'EOF'
Usage: bash scripts/wcss_submit.sh [options]
  --parallel N           Max simultaneous GPU jobs (default 6)
  --publish-pr           Optional Colab-style PR after archiving (default off)
  --campaign NAME        Persistent run group (default brats-spatial)
  --seed 42|67|2133      Only this seed; use a different campaign for a new plan
  --only-seed 42|67|2133 Submit only this seed from the existing plan (preserves indices)
  --only-models LIST    Comma-separated model presets from the existing plan
  --smoke                One epoch/8 cases, default seed 42, separate run group
  --context-slices N     Odd number of 2.5D MRI slices (default 17)
  --batch-size-25d N     Default 32
  --batch-size-3d N      Default 1
  --empty-frac F         Target empty-sample fraction for both modes (default 0.3)
  --patch-size N         Cubic 3D patch width (default 96)
  --patch-stride N       3D grid step (default patch size, must not exceed it)
  --epochs N             Default 100 (smoke always 1)
  --time SLURM_TIME      GPU task time limit (default 24:00:00, smoke 01:00:00)
  --mail-user ADDRESS    Optional Slurm failure notifications

Set BRATS_WORK to an absolute, persistent WCSS project storage path.
WCSS_ACCOUNT, WCSS_QOS, WCSS_GPU_PARTITION and WCSS_CPU_PARTITION may override
the default grant/partitions. Set GITHUB_TOKEN in the environment for PRs.
EOF
}

parallel=6
publish=no
name=brats-spatial
seed_filter=""
only_seed=""
only_models=""
mode=full
context=17
batch25=32
batch3=1
empty_frac=0.3
patch_size=96
patch_stride=""
epochs=100
time_limit=""
mail_user=""
while (($#)); do
    case "$1" in
        --parallel) parallel=${2:?Missing parallel count}; shift 2 ;;
        --publish-pr) publish=yes; shift ;;
        --campaign) name=${2:?Missing campaign name}; shift 2 ;;
        --seed) seed_filter=${2:?Missing seed}; shift 2 ;;
        --only-seed) only_seed=${2:?Missing seed to submit}; shift 2 ;;
        --only-models) only_models=${2:?Missing model list}; shift 2 ;;
        --smoke) mode=smoke; shift ;;
        --context-slices) context=${2:?Missing slice count}; shift 2 ;;
        --batch-size-25d) batch25=${2:?Missing batch size}; shift 2 ;;
        --batch-size-3d) batch3=${2:?Missing batch size}; shift 2 ;;
        --empty-frac) empty_frac=${2:?Missing empty fraction}; shift 2 ;;
        --patch-size) patch_size=${2:?Missing patch size}; shift 2 ;;
        --patch-stride) patch_stride=${2:?Missing patch stride}; shift 2 ;;
        --epochs) epochs=${2:?Missing epochs}; shift 2 ;;
        --time) time_limit=${2:?Missing time limit}; shift 2 ;;
        --mail-user) mail_user=${2:?Missing email address}; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
patch_stride=${patch_stride:-$patch_size}
for n in "$parallel" "$context" "$batch25" "$batch3" "$epochs" "$patch_size" "$patch_stride"; do
    [[ "$n" =~ ^[1-9][0-9]*$ ]] || { echo "Expected positive integer, got $n" >&2; exit 2; }
done
((context % 2 == 1)) || { echo "2.5D context_slices must be odd" >&2; exit 2; }
((patch_stride <= patch_size)) || { echo "3D patch stride must not exceed patch size" >&2; exit 2; }
[[ "$empty_frac" =~ ^0(\.[0-9]+)?$ ]] || { echo "Empty fraction must be in [0, 1), e.g. 0.3" >&2; exit 2; }
((parallel <= 18)) || { echo "Maximum 18 GPU tasks" >&2; exit 2; }
[[ "$name" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}$ ]] || { echo "Invalid campaign name" >&2; exit 2; }
[[ -z "$seed_filter" || "$seed_filter" =~ ^(42|67|2133)$ ]] || { echo "Invalid seed" >&2; exit 2; }
[[ -z "$only_seed" || "$only_seed" =~ ^(42|67|2133)$ ]] || { echo "Invalid seed to submit" >&2; exit 2; }
[[ -z "$only_models" || "$only_models" =~ ^(unet|attention_unet|unetplusplus)(25d|3d)(,(unet|attention_unet|unetplusplus)(25d|3d))*$ ]] || { echo "Invalid model list" >&2; exit 2; }
if [[ "$mode" == smoke ]]; then
    epochs=1
    seed_filter=${seed_filter:-42}
    time_limit=${time_limit:-01:00:00}
else
    time_limit=${time_limit:-24:00:00}
fi

: "${BRATS_WORK:?Set BRATS_WORK to persistent project storage}"
[[ "$BRATS_WORK" == /* && -d "$BRATS_WORK" ]] || { echo "BRATS_WORK must be an existing absolute path" >&2; exit 2; }
export BRATS_WORK
[[ -x "$BRATS_WORK/venv/bin/python" ]] || { echo "Missing $BRATS_WORK/venv/bin/python" >&2; exit 2; }
[[ -d "$BRATS_WORK/raw/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData" ]] || { echo "Missing BraTS training data" >&2; exit 2; }
account=${WCSS_ACCOUNT:-hpc-milmik3465-1797776150}
qos=${WCSS_QOS:-$account}
gpu_partition=${WCSS_GPU_PARTITION:-lem-gpu-short}
cpu_partition=${WCSS_CPU_PARTITION:-lem-cpu-short}
campaign="$BRATS_WORK/wcss/$name/$mode"
prefix="brats-$name-$mode"
mkdir -p "$campaign"/{runs,archives,logs}
exec 9>"$campaign/.submit.lock"
flock -n 9 || { echo "Another submission is active" >&2; exit 1; }
active=$(squeue -h -u "$USER" -n "$prefix-prep,$prefix-train,$prefix-final")
[[ -z "$active" ]] || { echo "Campaign already has queued/running jobs; inspect wcss_status.sh or choose another campaign" >&2; exit 1; }

# Seed-major indices. The first six tasks are submitted in their own wave
# below, so another seed cannot displace the initial seed-42 experiments.
plan=""
for seed in 42 67 2133; do
    [[ -z "$seed_filter" || "$seed" == "$seed_filter" ]] || continue
    for model in unet25d attention_unet25d unetplusplus25d unet3d attention_unet3d unetplusplus3d; do
        plan+="$seed"$'\t'"$model"$'\n'
    done
done
settings=$(printf 'mode=%s\ncontext=%s\nbatch25=%s\nbatch3=%s\nepochs=%s\npatch_sampling=grid-v1\npatch_size=%s\npatch_stride=%s\nempty_frac=%s\naccount=%s\nqos=%s' "$mode" "$context" "$batch25" "$batch3" "$epochs" "$patch_size" "$patch_stride" "$empty_frac" "$account" "$qos")
if [[ -e "$campaign/settings.txt" || -e "$campaign/plan.tsv" ]]; then
    [[ -f "$campaign/settings.txt" && -f "$campaign/plan.tsv" ]] || { echo "Incomplete campaign metadata; choose a fresh campaign" >&2; exit 1; }
    [[ "$(cat "$campaign/settings.txt")" == "$settings" && "$(cat "$campaign/plan.tsv")" == "${plan%$'\n'}" ]] || {
        echo "This campaign uses different settings or seeds; choose a new --campaign" >&2; exit 2;
    }
else
    printf '%s\n' "$settings" > "$campaign/settings.txt"
    printf '%s' "$plan" > "$campaign/plan.tsv"
fi
count=$(wc -l < "$campaign/plan.tsv")
((count > 0)) || exit 2
common=(--parsable --account="$account" --qos="$qos" --export=ALL)
if [[ -n "$mail_user" ]]; then
    [[ "$mail_user" == *@* ]] || { echo "Invalid email address" >&2; exit 2; }
    common+=(--mail-user="$mail_user" --mail-type=FAIL,ARRAY_TASKS)
fi
record_job() {
    local kind=$1 job=${2%%;*}
    [[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch output: $2" >&2; return 1; }
    printf '%s\t%s\n' "$kind" "$job" >> "$campaign/jobs.tsv" || return 1
    printf '%s\n' "$job"
}

# Retries only allocate GPUs for unfinished runs. Recover archive/publication
# tasks on CPUs, without needing another GPU or preprocessing allocation.
first_tasks=()
later_tasks=()
ready_tasks=()
task=0
selected_count=0
while IFS=$'\t' read -r seed model; do
    if [[ -n "$only_seed" && "$seed" != "$only_seed" ]]; then
        task=$((task + 1))
        continue
    fi
    if [[ -n "$only_models" && ",$only_models," != *",$model,"* ]]; then
        task=$((task + 1))
        continue
    fi
    selected_count=$((selected_count + 1))
    run="$campaign/runs/$model/seed-$seed"
    archive="$campaign/archives/run_${seed}_${model}.zip"
    if [[ -f "$run/.training-complete" ]]; then
        if [[ ! -f "$archive" || -f "$run/main.log" || -f "$run/ckpts/best.pt" ]]; then
            ready_tasks+=("$task")
        elif [[ "$publish" == yes ]] && ! grep -q '^published ' "$run/.publication-status" 2>/dev/null; then
            ready_tasks+=("$task")
        fi
    elif [[ -e "$archive" ]]; then
        echo "Archive exists without completion marker: $archive; inspect manually." >&2
        exit 1
    elif ((task < 6)); then
        first_tasks+=("$task")
    else
        later_tasks+=("$task")
    fi
    task=$((task + 1))
done < "$campaign/plan.tsv"
((selected_count > 0)) || { echo "Selected seed/models are not present in the campaign plan" >&2; exit 2; }

join_indices() { local IFS=,; printf '%s' "$*"; }

if ((${#ready_tasks[@]})); then
    ready=$(join_indices "${ready_tasks[@]}")
    recovery=$(record_job finalize "$(sbatch "${common[@]}" --partition="$cpu_partition" --job-name="$prefix-final" \
        --array="$ready%2" --output="$campaign/logs/final-%A_%a.out" scripts/wcss_finalize.sbatch "$campaign" "$publish")")
    printf 'CPU-only recovery array: %s (%s)\n' "$recovery" "$ready"
fi

if ((! ${#first_tasks[@]} && ! ${#later_tasks[@]})); then
    printf 'No GPU training required. Archives: %s/archives\n' "$campaign"
    exit 0
fi

# Preprocessing uses CPU only. Existing per-scan cache files are reused.
prep=$(record_job prep "$(env -u GITHUB_TOKEN sbatch "${common[@]}" --partition="$cpu_partition" --job-name="$prefix-prep" \
    --output="$campaign/logs/prep-%j.out" scripts/wcss_prepare.sbatch "$mode" "$patch_size" "$patch_stride")")
submit_wave() {
    local range=$1 dependency=$2 train final
    train=$(record_job train "$(env -u GITHUB_TOKEN sbatch "${common[@]}" --partition="$gpu_partition" --job-name="$prefix-train" \
        --array="$range%$parallel" --time="$time_limit" --dependency="$dependency" --kill-on-invalid-dep=yes \
        --output="$campaign/logs/train-%A_%a.out" scripts/wcss_train_array.sbatch "$campaign" "$mode" "$context" "$batch25" "$batch3" "$epochs" "$patch_size" "$patch_stride" "$empty_frac")") || return 1
    # Each CPU finalizer waits only for its own successful GPU task.
    final=$(record_job finalize "$(sbatch "${common[@]}" --partition="$cpu_partition" --job-name="$prefix-final" \
        --array="$range%2" --dependency="aftercorr:$train" --kill-on-invalid-dep=yes \
        --output="$campaign/logs/final-%A_%a.out" scripts/wcss_finalize.sbatch "$campaign" "$publish")") || return 1
    printf 'GPU array %s | CPU finalizers %s | indices %s\n' "$train" "$final" "$range" >&2
    printf '%s\n' "$train"
}
dependency="afterok:$prep"
if ((${#first_tasks[@]})); then
    first=$(submit_wave "$(join_indices "${first_tasks[@]}")" "$dependency")
    printf 'First seed array: %s\n' "$first"
    # If one run fails, the remaining seeds may still proceed; successful
    # results in the first wave are already finalized independently.
    dependency+=",afterany:$first"
fi
if ((${#later_tasks[@]})); then
    second=$(submit_wave "$(join_indices "${later_tasks[@]}")" "$dependency")
    printf 'Next seeds array: %s\n' "$second"
fi
printf 'Campaign: %s\nPrepare: %s\n' "$campaign" "$prep"
printf 'Selected tasks: %s/%s, concurrent GPUs: %s, task time limit: %s\n' "$selected_count" "$count" "$parallel" "$time_limit"
printf 'Archives: %s/archives\nMonitor: bash scripts/wcss_status.sh --campaign %s%s\n' "$campaign" "$name" "$([[ "$mode" == smoke ]] && echo ' --smoke' || true)"
