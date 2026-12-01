# HPC Assignment 4

The repository includes individual runs, five-run averages, and GNUplot figures for all measured workloads. See [benchmark status](README.md#benchmark-status).

The dot-product vectors have 1,000,000,000 elements each. Two 32-bit vectors of the handout's stated length of 10^18 would require 8 × 10^18 bytes. The GPU experiments used an A100 2g.10gb MIG slice with four assigned logical CPUs on `dgxa`.

## Build

The production binaries were built on the DGX login host with CUDA 12.4 and GCC 11.4. Run the binaries in a Slurm allocation on the compute node. The `benchmark.sh` runner uses binaries from the directory where the job was submitted. Build and submit the jobs from `source/`.

```bash
make -j2 \
  CXXFLAGS='-O3 -march=x86-64-v3 -fopenmp' \
  NVFLAGS='-O3 -gencode arch=compute_80,code=sm_80 -std=c++14 -Xcompiler -O3,-march=x86-64-v3,-fopenmp -lgomp'
```

## Benchmark and check the outputs

Submit each workload from the directory holding the source and binaries. The account's one-GPU limit can serialize these jobs.

```bash
sbatch -J a4_verify -p gpu_student -A student -w dgxa --gres=gpu:a100_2g.10gb:1 \
  -c 4 --mem=12G -t 00:15:00 -o slurm-%j-smoke.log smoke.sh

# Submit after the correctness check completes successfully.
sbatch -J a4_dot -p gpu_student -A student -w dgxa --gres=gpu:a100_2g.10gb:1 \
  -c 4 --mem=12G -t 02:00:00 -o slurm-%j-dot.log benchmark.sh dot
sbatch -J a4_4096 -p gpu_student -A student -w dgxa --gres=gpu:a100_2g.10gb:1 \
  -c 4 --mem=6G -t 08:00:00 -o slurm-%j-4096.log benchmark.sh 4096
sbatch -J a4_8192 -p gpu_student -A student -w dgxa --gres=gpu:a100_2g.10gb:1 \
  -c 4 --mem=6G -t 36:00:00 -o slurm-%j-8192.log benchmark.sh 8192
```

From the repository root, run `python3 source/validate_results.py results dot 4096 8192` to validate every workload. Use `gnuplot -e "dotN='1000000000'" source/plots.gp` to regenerate the figures. The independent verifier in `source/verify_references.cpp` checks the three full-size reference files using OpenBLAS and regenerated input pairs.
