# HPC Assignment 4

These are the verified CUDA and OpenMP benchmark results from the Mahindra University DGX, completed December 1, 2026.

## Benchmark status

| Workload | Completed experiments | Verified parallel runs |
| --- | --- | ---: |
| Dot product, one billion elements per vector | Sequential runs, CUDA launch sweep, CPU/GPU split sweep, and launch sweep at the selected split | 335 / 335 |
| Matrix power A⁷, 4096 × 4096 | Sequential runs, CUDA launch sweep, CPU/GPU split sweep, and launch sweep at the selected split | 335 / 335 |
| Matrix power A⁷, 8192 × 8192 | Sequential runs, CUDA launch sweep, CPU/GPU split sweep, and launch sweep at the selected split | 335 / 335 |

Each configuration contains five runs. The dot-product result is **120** on the sequential, CUDA, and OpenMP/CUDA paths. All **1,005** parallel runs matched their sequential references. The independent audit reproduced the dot product and every entry of both full-size matrices.

## Results for the report

| Workload | Sequential mean | Fastest CUDA kernel | Fastest CUDA end to end | Fastest CPU share at 256 threads and 64 blocks |
| --- | ---: | ---: | ---: | --- |
| Dot product | 1.659 s | 21.985 ms (75.47×) | 342.331 ms (4.85×) | 50% CPU, 175.500 ms (9.45×) |
| 4096 × 4096 | 95.311 s | 894.044 ms (106.61×) | 904.916 ms (105.33×) | 0% CPU, 906.447 ms (105.15×) |
| 8192 × 8192 | 804.127 s | 7.182 s (111.96×) | 7.226 s (111.28×) | 0% CPU, 7.216 s (111.43×) |

The fastest CUDA results in this table used 256 threads per block and 64 blocks. Kernel speedups use CUDA-event times. End-to-end speedups use wall-clock times that include data transfers. The one-billion-element dot-product sequential timings varied from 454.741 ms to 3,080.114 ms. Its speedups use the mean of all five runs.

The handout gives a dot-product length of 10¹⁸. Two 32-bit vectors at that length would require 8 × 10¹⁸ bytes. All measurements here use **10⁹ elements per vector**. Course approval for that substitution is unconfirmed.

## Files

- [Source and Slurm runners](source), including the CUDA and OpenMP implementations, sequential references, smoke tests, and validation script.
- [Raw timings and averages](results). Each `*_runs.csv` stores the individual timings and verification flags. The `.dat` tables store the five-run averages and speedups.
- [GNUplot figures](plots). All 21 plots cover the CUDA launch sweeps and OpenMP/CUDA experiments.
- [Benchmark report](REPORT.md) and [independent reference audit](results/reference-verification.txt).
- [Build and run instructions](REPRODUCE.md).
