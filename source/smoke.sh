#!/usr/bin/env bash
set -euo pipefail

source_dir=$SLURM_SUBMIT_DIR
cd "$source_dir"
export PATH=/usr/local/cuda/bin:$PATH
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PROC_BIND=close OMP_PLACES=cores
mkdir "smoke-$SLURM_JOB_ID"
cd "smoke-$SLURM_JOB_ID"
nvidia-smi -L
../matpow_seq 97 1
../dot_seq 1000003 1
../matpow_gpu 97 1 32,64,128,256 1,2,4,8,16,32,64
../dot_gpu 1000003 1 32,64,128,256 1,2,4,8,16,32,64
../matpow_hetero 97 1 0,37,100 32,256 1,2,4,64 4 smoke
../dot_hetero 1000003 1 0,37,100 32,256 1,2,4,64 4 smoke

python3 - <<'PY'
import csv
import struct
from pathlib import Path

expected = {
    'matpow_gpu_n97_runs.csv': 28,
    'dot_gpu_N1000003_runs.csv': 28,
    'matpow_hetero_n97_smoke_runs.csv': 24,
    'dot_hetero_N1000003_smoke_runs.csv': 24,
}
for filename, count in expected.items():
    with (Path('results') / filename).open() as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != count or any(row['verified'] != '1' for row in rows):
        raise SystemExit(f'{filename}: expected {count} verified runs, saw {len(rows)} rows')

mask = (1 << 64) - 1

def entry(seed, index):
    word = (seed * 0xD1B54A32D192ED03 + index + 0x9E3779B97F4A7C15) & mask
    word = ((word ^ (word >> 30)) * 0xBF58476D1CE4E5B9) & mask
    word = ((word ^ (word >> 27)) * 0x94D049BB133111EB) & mask
    return (word ^ (word >> 31)) % 3 - 1

n = 97
matrix = [[entry(2026, row * n + col) for col in range(n)] for row in range(n)]
columns = list(zip(*matrix))
power = matrix
for _ in range(6):
    power = [[sum(a * b for a, b in zip(row, col)) for col in columns] for row in power]
reference = Path(f'refs/matpow_ref_n{n}.bin').read_bytes()
actual = struct.unpack_from(f'<{n * n}q', reference, 16)
assert actual == tuple(cell for row in power for cell in row), 'Independent A^7 comparison failed'

length = 1000003
dot_ref = int(Path(f'refs/dot_ref_N{length}.txt').read_text().split()[0])
assert dot_ref == sum(entry(11, i) * entry(22, i) for i in range(length)), 'Independent dot comparison failed'
print(f'Passed {sum(expected.values())} DGX smoke runs and both independent Python checks.')
PY

../dot_seq 1000000000 1
../dot_gpu 1000000000 1 256 64
../dot_hetero 1000000000 1 40 256 64 4 capacity
awk -F, 'NR == 2 { exit ($7 != 1) } END { if (NR != 2) exit 1 }' results/dot_gpu_N1000000000_runs.csv
awk -F, 'NR == 2 { exit ($10 != 1) } END { if (NR != 2) exit 1 }' results/dot_hetero_N1000000000_capacity_runs.csv
echo 'Full-length dot workload fit and matched the sequential reference.'
