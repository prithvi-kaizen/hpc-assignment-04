// kernels.cuh -- CUDA kernels shared by the GPU and heterogeneous programs
#pragma once
#include "common.h"
#include <cuda_runtime.h>

#define TILE 32

// ---------------------------------------------------------------------------
// Tiled matrix multiply: C[r][c] = sum_k A[r][k] * B[k][c] for rows [rowStart,rowEnd).
// One block computes one 32x32 output tile at a time using shared memory.
// T threads per block (32..256): each thread owns 1024/T outputs of the tile,
// all in the same column, so a warp reads one row of Bs (no bank conflicts)
// and a broadcast value from As.
// Grid-stride over tiles -> works for ANY number of blocks (1..64 as required).
// ---------------------------------------------------------------------------
template <int T>
__global__ void matmul_tiled(const ll* __restrict__ A, const ll* __restrict__ B,
                             ll* __restrict__ C, int n, int rowStart, int rowEnd) {
    constexpr int E  = (TILE * TILE) / T;   // outputs per thread
    constexpr int RS = T / TILE;            // row step between a thread's outputs
    __shared__ ll As[TILE][TILE];
    __shared__ ll Bs[TILE][TILE];

    const int c  = threadIdx.x & 31;        // column inside the tile
    const int r0 = threadIdx.x >> 5;        // first row inside the tile
    const int tilesR = (rowEnd - rowStart + TILE - 1) / TILE;
    const int tilesC = (n + TILE - 1) / TILE;
    const int numTiles = tilesR * tilesC;

    for (int t = blockIdx.x; t < numTiles; t += gridDim.x) {
        const int rowBase = rowStart + (t / tilesC) * TILE;
        const int colBase = (t % tilesC) * TILE;
        ll acc[E];
        #pragma unroll
        for (int j = 0; j < E; j++) acc[j] = 0;

        for (int kt = 0; kt < n; kt += TILE) {
            #pragma unroll
            for (int j = 0; j < E; j++) {          // cooperative, coalesced loads
                const int r = r0 + j * RS;
                const int gr = rowBase + r, gk = kt + c;
                As[r][c] = (gr < rowEnd && gk < n) ? A[(size_t)gr * n + gk] : 0;
                const int gk2 = kt + r, gc = colBase + c;
                Bs[r][c] = (gk2 < n && gc < n) ? B[(size_t)gk2 * n + gc] : 0;
            }
            __syncthreads();
            #pragma unroll 8
            for (int k = 0; k < TILE; k++) {
                const ll b = Bs[k][c];
                #pragma unroll
                for (int j = 0; j < E; j++) acc[j] += As[r0 + j * RS][k] * b;
            }
            __syncthreads();
        }
        #pragma unroll
        for (int j = 0; j < E; j++) {
            const int gr = rowBase + r0 + j * RS, gc = colBase + c;
            if (gr < rowEnd && gc < n) C[(size_t)gr * n + gc] = acc[j];
        }
    }
}

static inline void launch_matmul(int threads, int blocks, const ll* A, const ll* B, ll* C,
                          int n, int r0, int r1, cudaStream_t s = 0) {
    if (r1 <= r0) return;
    switch (threads) {
        case 32:  matmul_tiled<32> <<<blocks, 32,  0, s>>>(A, B, C, n, r0, r1); break;
        case 64:  matmul_tiled<64> <<<blocks, 64,  0, s>>>(A, B, C, n, r0, r1); break;
        case 128: matmul_tiled<128><<<blocks, 128, 0, s>>>(A, B, C, n, r0, r1); break;
        case 256: matmul_tiled<256><<<blocks, 256, 0, s>>>(A, B, C, n, r0, r1); break;
        default: fprintf(stderr, "threads must be 32, 64, 128 or 256\n"); exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Dot product of int vectors (values -1/0/1), 64-bit result.
// Each thread reads 4 ints at a time (one 16-byte int4 load) in a grid-stride
// loop -> works for any number of blocks. Reduction: warp shuffle -> shared
// memory -> one atomicAdd per block.
// Pointers must be 16-byte aligned (cudaMalloc + offsets that are multiples of 4 ints).
// ---------------------------------------------------------------------------
__global__ void dot_kernel(const int* __restrict__ a, const int* __restrict__ b,
                           size_t n, unsigned long long* out) {
    long long sum = 0;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const size_t n4 = n / 4;
    const int4* a4 = reinterpret_cast<const int4*>(a);
    const int4* b4 = reinterpret_cast<const int4*>(b);
    for (size_t i = tid; i < n4; i += stride) {
        const int4 x = a4[i], y = b4[i];
        sum += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
    }
    for (size_t i = n4 * 4 + tid; i < n; i += stride) sum += a[i] * b[i];   // tail

    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    __shared__ long long warpSum[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) warpSum[w] = sum;
    __syncthreads();
    if (w == 0) {
        sum = (lane < (int)(blockDim.x >> 5)) ? warpSum[lane] : 0;
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (lane == 0) atomicAdd(out, (unsigned long long)sum);   // two's complement add
    }
}

// Stop early with a clear message if the data will not fit in GPU memory.
static inline void check_gpu_mem(size_t need, const char* what) {
    size_t freeB, totalB; CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));
    if (need > freeB) {
        fprintf(stderr, "%s needs %.2f GB on the GPU but only %.2f GB is free -- use a smaller size.\n",
                what, need / 1e9, freeB / 1e9);
        exit(1);
    }
}

static inline void gpu_warmup() {
    CUDA_CHECK(cudaFree(0));
    unsigned long long* d; CUDA_CHECK(cudaMalloc(&d, 8));
    CUDA_CHECK(cudaMemset(d, 0, sizeof(*d)));
    dot_kernel<<<1, 32>>>(nullptr, nullptr, 0, d);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaFree(d));
}
