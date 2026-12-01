#!/usr/bin/env bash
set -euo pipefail

source_dir=$SLURM_SUBMIT_DIR
workload=${1:?usage: benchmark.sh dot|4096|8192}
case "$workload" in
    dot|4096|8192) ;;
    *) printf 'Unsupported workload: %s\n' "$workload" >&2; exit 2 ;;
esac

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_PLACES=cores
threads=32,64,128,256
blocks=1,2,4,8,16,32,64
shares=0,10,20,30,40,50,60,70,80,90,100
repeats=5
streams=4
vector_length=1000000000

run_dir="$source_dir/benchmark-$workload-$SLURM_JOB_ID"
mkdir "$run_dir"
cd "$run_dir"
mkdir results
{
    date --iso-8601=seconds
    hostname
    printf 'Slurm job: %s\nOpenMP threads: %s\nCUDA_VISIBLE_DEVICES: %s\n' \
        "$SLURM_JOB_ID" "$OMP_NUM_THREADS" "${CUDA_VISIBLE_DEVICES:-unset}"
    taskset -pc "$$"
    lscpu | awk '/^Model name:|^CPU\(s\):|^NUMA node\(s\):/'
    nvidia-smi -L
    nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u
    sha256sum "$source_dir"/{matpow_seq,matpow_gpu,matpow_hetero,dot_seq,dot_gpu,dot_hetero}
} > "results/environment-$workload.txt"

run() {
    local program=$1
    shift
    printf '\n[%s] %s %s\n' "$(date --iso-8601=seconds)" "$program" "$*"
    stdbuf -oL "$source_dir/$program" "$@"
}

best_share() {
    awk '
        /^#/ { next }
        /FAILED/ { invalid = 1; next }
        NF >= 8 { if (!count || $4 < best) { best = $4; share = $1 }; count++ }
        END { if (invalid || count != 11) exit 1; print share }
    ' "$1"
}

if [[ $workload == dot ]]; then
    run dot_seq "$vector_length" "$repeats"
    run dot_gpu "$vector_length" "$repeats" "$threads" "$blocks"
    run dot_hetero "$vector_length" "$repeats" "$shares" 256 64 "$streams" split
    share=$(best_share "results/dot_hetero_N${vector_length}_split.dat")
    run dot_hetero "$vector_length" "$repeats" "$share" "$threads" "$blocks" "$streams" tb
else
    run matpow_seq "$workload" "$repeats"
    run matpow_gpu "$workload" "$repeats" "$threads" "$blocks"
    run matpow_hetero "$workload" "$repeats" "$shares" 256 64 "$streams" split
    share=$(best_share "results/matpow_hetero_n${workload}_split.dat")
    run matpow_hetero "$workload" "$repeats" "$share" "$threads" "$blocks" "$streams" tb
fi

python3 "$source_dir/validate_results.py" results "$workload" | tee "results/validation-$workload.txt"
printf '[%s] Completed and validated %s\n' "$(date --iso-8601=seconds)" "$workload"
