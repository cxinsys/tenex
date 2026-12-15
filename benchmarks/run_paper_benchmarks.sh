#!/usr/bin/env bash
# Reproduce the TENEX timing grid reported in the paper.
#
# Usage:
#   bash benchmarks/run_paper_benchmarks.sh DATA_ROOT OUTPUT_DIR [MAX_GPUS] [REPEATS]
#
# DATA_ROOT must contain mesc/, skin/, zebrafish/, and cengen/ with the exact
# filenames listed in data/README.md.  Each run uses one untimed warm-up and,
# by default, five benchmark repetitions.  The JSON record contains the resolved
# inputs, exact command, individual times, environment, and selected GPUs.
# Set RUN_FASTTENET=1 to add the single-GPU FastTENET baseline (no warm-up,
# three repetitions) at the four dataset-specific batch sizes used in the paper.

set -euo pipefail

if [[ $# -lt 2 || $# -gt 4 ]]; then
    echo "usage: $0 DATA_ROOT OUTPUT_DIR [MAX_GPUS] [REPEATS]" >&2
    exit 2
fi

DATA_ROOT=$1
OUTPUT_DIR=$2
MAX_GPUS=${3:-1}
REPEATS=${4:-5}
PYTHON_BIN=${PYTHON_BIN:-python}
RUN_FASTTENET=${RUN_FASTTENET:-0}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

case "$RUN_FASTTENET" in
    0|1) ;;
    *) echo "RUN_FASTTENET must be 0 or 1" >&2; exit 2 ;;
esac

declare -A FASTTENET_BATCH_SIZE=(
    [mesc]=2048
    [skin]=2048
    [zebrafish]=32768
    [cengen]=4096
)

if [[ ! -d "$DATA_ROOT" ]]; then
    echo "data root does not exist: $DATA_ROOT" >&2
    exit 2
fi
if ! [[ "$MAX_GPUS" =~ ^[1-9][0-9]*$ && "$REPEATS" =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_GPUS and REPEATS must be positive integers" >&2
    exit 2
fi

mkdir -p "$OUTPUT_DIR"

wait_for_idle_host_and_gpus() {
    local calm=0 busy apps load_one threads load_limit
    threads=$(getconf _NPROCESSORS_ONLN)
    load_limit=$(awk -v n="$threads" 'BEGIN { print n / 8.0 }')
    while (( calm < 3 )); do
        busy=$(nvidia-smi --query-gpu=utilization.gpu \
            --format=csv,noheader,nounits | sort -n | tail -1)
        apps=$( { nvidia-smi --query-compute-apps=pid --format=csv,noheader \
            2>/dev/null || true; } | sed '/^$/d' | wc -l)
        load_one=$(awk '{print $1}' /proc/loadavg)
        if (( busy < 10 && apps == 0 )) \
            && awk -v current_load="$load_one" -v limit="$load_limit" \
                'BEGIN { exit !(current_load <= limit) }'; then
            calm=$((calm + 1))
        else
            calm=0
        fi
        sleep 5
    done
}

for dataset in mesc skin zebrafish cengen; do
    "$PYTHON_BIN" "$SCRIPT_DIR/run_benchmark.py" \
        --dataset "$dataset" \
        --data-root "$DATA_ROOT" \
        --validate-only
done

for dataset in mesc skin zebrafish cengen; do
    for n_gpus in 1 2 4 8; do
        if (( n_gpus > MAX_GPUS )); then
            continue
        fi
        output_json="$OUTPUT_DIR/${dataset}_${n_gpus}gpu.json"
        output_log="$OUTPUT_DIR/${dataset}_${n_gpus}gpu.log"
        fasttenet_args=()
        if (( RUN_FASTTENET == 1 && n_gpus == 1 )); then
            fasttenet_args=(
                --compare-fasttenet
                --fasttenet-batch-size "${FASTTENET_BATCH_SIZE[$dataset]}"
                --fasttenet-warmup 0
                --fasttenet-repeats 3
            )
        fi
        wait_for_idle_host_and_gpus
        echo "[TENEX] dataset=$dataset GPUs=$n_gpus output=$output_json"
        "$PYTHON_BIN" "$SCRIPT_DIR/run_benchmark.py" \
            --dataset "$dataset" \
            --data-root "$DATA_ROOT" \
            --label "$dataset" \
            --accelerator cuda \
            --native \
            --n-gpus "$n_gpus" \
            --tau 1 \
            --coarsening auto \
            --warmup 1 \
            --repeats "$REPEATS" \
            --hash-inputs \
            "${fasttenet_args[@]}" \
            --json-out "$output_json" \
            2>&1 | tee "$output_log"
    done
done
