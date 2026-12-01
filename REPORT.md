# HPC Assignment 4

Mahindra University DGX · CUDA and OpenMP

## Method

Measurements were taken on `dgxa` using an NVIDIA A100 2g.10gb MIG instance and an AMD EPYC 7742 host. The reference used one CPU computation thread. The heterogeneous code used four OpenMP threads and up to four CUDA streams.

For each workload, the GPU launch grid uses 32, 64, 128, and 256 threads per block and 1, 2, 4, 8, 16, 32, and 64 blocks. The heterogeneous split sweeps 0% to 100% CPU in 10-point steps at 256 threads and 64 blocks. A full grid sweep follows at the fastest measured split.

Each configuration has five runs. CUDA events measure the GPU kernel, and `gettimeofday` measures the sequential and end-to-end runtime. Speedups use the five-run average sequential time. The timed matrix calculation includes four products for A⁷. Data generation is outside the timed interval.

The dot-product benchmark uses 10⁹ elements per vector. Two 32-bit vectors of the handout’s stated length of 10¹⁸ would require 8 × 10¹⁸ bytes.

## Verification

All 1,005 production parallel runs matched the sequential references element by element for matrix power and exactly for dot product. The independent verifier reproduced both full-size matrices using an alternative multiplication order and reproduced the dot product from regenerated inputs.

## Matrix power, 4096 × 4096

Sequential timings 95.92 s, 94.85 s, 95.16 s, 95.3 s, 95.32 s. Mean 95.31 s.

| Fastest configuration | Settings | Mean time | Speedup |
| --- | --- | ---: | ---: |
| GPU kernel | 256 threads / 64 blocks | 894 ms | 107x |
| GPU end to end | 256 threads / 64 blocks | 904.9 ms | 105x |
| CPU share sweep | 0% CPU at 256 threads / 64 blocks | 906.4 ms | 105x |
| CPU share + launch sweep | 0% CPU at 256 threads / 64 blocks | 906.5 ms | 105x |

![GPU end-to-end speedup](plots/matpow_gpu_n4096_speedup_total.png)

![CPU and GPU speedup by launch configuration](plots/matpow_hetero_n4096_tb_speedup.png)

![Runtime by CPU share](plots/matpow_hetero_n4096_split_time.png)

## Matrix power, 8192 × 8192

Sequential timings 805.2 s, 803.8 s, 803.9 s, 804.2 s, 803.5 s. Mean 804.1 s.

| Fastest configuration | Settings | Mean time | Speedup |
| --- | --- | ---: | ---: |
| GPU kernel | 256 threads / 64 blocks | 7.182 s | 112x |
| GPU end to end | 256 threads / 64 blocks | 7.226 s | 111x |
| CPU share sweep | 0% CPU at 256 threads / 64 blocks | 7.216 s | 111x |
| CPU share + launch sweep | 0% CPU at 128 threads / 64 blocks | 7.209 s | 112x |

![GPU end-to-end speedup](plots/matpow_gpu_n8192_speedup_total.png)

![CPU and GPU speedup by launch configuration](plots/matpow_hetero_n8192_tb_speedup.png)

![Runtime by CPU share](plots/matpow_hetero_n8192_split_time.png)

## Dot product, one billion elements

Sequential timings 943 ms, 2.486 s, 3.08 s, 1.331 s, 454.7 ms. Mean 1.659 s.

| Fastest configuration | Settings | Mean time | Speedup |
| --- | --- | ---: | ---: |
| GPU kernel | 256 threads / 64 blocks | 21.99 ms | 75.5x |
| GPU end to end | 256 threads / 64 blocks | 342.3 ms | 4.85x |
| CPU share sweep | 50% CPU at 256 threads / 64 blocks | 175.5 ms | 9.45x |
| CPU share + launch sweep | 50% CPU at 256 threads / 64 blocks | 175.7 ms | 9.44x |

![GPU end-to-end speedup](plots/dot_gpu_N1000000000_speedup_total.png)

![CPU and GPU speedup by launch configuration](plots/dot_hetero_N1000000000_tb_speedup.png)

![Runtime by CPU share](plots/dot_hetero_N1000000000_split_time.png)
