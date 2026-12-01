// matpow_hetero.cu -- Problem 3(a): A^7 with CPU (OpenMP) + GPU (CUDA streams)
// Rows of every product are split: the last X% of rows are computed by the CPU
// cores (OpenMP), the first Y% = (100-X)% by the GPU. The GPU rows are cut into
// chunks, one per stream, so the device->host copy of one chunk overlaps with the
// kernel of another chunk and with the CPU work.
// After each product the two parts are exchanged so both sides hold the full
// matrix for the next product (this exchange is included in the run time).
//
// Usage: ./matpow_hetero <n> [reps=5] [cpu_pct_list=0,10,...,100]
//                        [threads_list=256] [blocks_list=64] [streams=4] [tag=split]
//   blocks = TOTAL blocks on the GPU, divided over the streams.
//   tag    = name of the output file: results/matpow_hetero_n<n>_<tag>.dat
// Number of CPU threads: OMP_NUM_THREADS.
#include "kernels.cuh"

struct Ctx {
    int n, threads, blocks, S; cudaStream_t* st; cudaEvent_t e0, e1;
    double gpu_ms, cpu_ms;
};

// One product C = X*Y. Host and device copies of X and Y are both complete.
static void hetero_mul(Ctx& c, const ll* hX, const ll* hY, ll* hC,
                       const ll* dX, const ll* dY, ll* dC, int gpuRows, bool last) {
    const int n = c.n; const size_t row = (size_t)n * sizeof(ll);
    if (gpuRows > 0) {
        // use as many streams as possible, but never more streams than blocks,
        // so the total number of blocks is exactly c.blocks
        const int used = std::min(c.S, c.blocks);
        const int chunk = (((gpuRows + used - 1) / used) + TILE - 1) / TILE * TILE;
        CUDA_CHECK(cudaEventRecord(c.e0, 0));
        int s = 0;
        for (int r0 = 0; r0 < gpuRows; r0 += chunk, s++) {
            const int r1 = std::min(r0 + chunk, gpuRows);
            const int b = c.blocks / used + (s < c.blocks % used ? 1 : 0);
            launch_matmul(c.threads, b, dX, dY, dC, n, r0, r1, c.st[s]);
            CUDA_CHECK(cudaMemcpyAsync(hC + (size_t)r0 * n, dC + (size_t)r0 * n,
                                       (size_t)(r1 - r0) * row, cudaMemcpyDeviceToHost, c.st[s]));
        }
        CUDA_CHECK(cudaEventRecord(c.e1, 0));   // legacy default stream waits for all streams
    }
    // CPU share runs on the host while the GPU streams work asynchronously
    const double t0 = wall_ms();
    matmul_cpu(hX, hY, hC, n, gpuRows, n, true);
    c.cpu_ms += wall_ms() - t0;

    if (gpuRows > 0) {
        CUDA_CHECK(cudaDeviceSynchronize());
        float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, c.e0, c.e1)); c.gpu_ms += ms;
        if (!last && gpuRows < n)   // send the CPU rows to the GPU for the next product
            CUDA_CHECK(cudaMemcpy(dC + (size_t)gpuRows * n, hC + (size_t)gpuRows * n,
                                  (size_t)(n - gpuRows) * row, cudaMemcpyHostToDevice));
    }
}

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 4096;
    int reps = argc > 2 ? atoi(argv[2]) : 5;
    std::vector<int> PCT = parse_list(argc > 3 ? argv[3] : "0,10,20,30,40,50,60,70,80,90,100");
    std::vector<int> TH  = parse_list(argc > 4 ? argv[4] : "256");
    std::vector<int> BL  = parse_list(argc > 5 ? argv[5] : "64");
    Ctx c; c.n = n;
    c.S = argc > 6 ? atoi(argv[6]) : 4;
    const char* tag = argc > 7 ? argv[7] : "split";
    make_dirs();
    int ompT = 1;
#ifdef _OPENMP
    ompT = omp_get_max_threads();
#endif

    const size_t bytes = (size_t)n * n * sizeof(ll);
    ll *hA, *hX, *hY, *hZ, *hRef = (ll*)malloc(bytes);
    CUDA_CHECK(cudaMallocHost(&hA, bytes)); CUDA_CHECK(cudaMallocHost(&hX, bytes));
    CUDA_CHECK(cudaMallocHost(&hY, bytes)); CUDA_CHECK(cudaMallocHost(&hZ, bytes));
    init_matrix(hA, n, SEED_MAT);
    const double seq_ms = load_mat_ref(n, hRef);
    printf("n=%d seq=%.2f ms | %d streams | CPU: %d OpenMP threads\n", n, seq_ms, c.S, ompT);

    check_gpu_mem(4 * bytes, "A^7");
    ll *dA, *dX, *dY, *dZ;
    CUDA_CHECK(cudaMalloc(&dA, bytes)); CUDA_CHECK(cudaMalloc(&dX, bytes));
    CUDA_CHECK(cudaMalloc(&dY, bytes)); CUDA_CHECK(cudaMalloc(&dZ, bytes));
    c.st = new cudaStream_t[c.S];
    for (int s = 0; s < c.S; s++) CUDA_CHECK(cudaStreamCreate(&c.st[s]));
    CUDA_CHECK(cudaEventCreate(&c.e0)); CUDA_CHECK(cudaEventCreate(&c.e1));
    gpu_warmup();

    char p1[160], p2[160];
    snprintf(p1, sizeof p1, "results/matpow_hetero_n%d_%s_runs.csv", n, tag);
    snprintf(p2, sizeof p2, "results/matpow_hetero_n%d_%s.dat", n, tag);
    FILE* fr = open_append(p1, "cpu_pct,gpu_pct,threads,blocks,run,total_ms,gpu_ms,cpu_ms,verified,streams,omp_threads");
    FILE* fs = open_append(p2, "# cpu_pct threads blocks avg_total_ms speedup avg_gpu_ms avg_cpu_ms seq_ms");

    for (int X : PCT) for (int T : TH) for (int B : BL) {
        c.threads = T; c.blocks = B;
        const int cpuRows = (int)((long long)n * X / 100);
        const int gpuRows = n - cpuRows;
        double sT = 0, sG = 0, sC = 0; bool allOk = true;
        for (int r = 1; r <= reps; r++) {
            c.gpu_ms = c.cpu_ms = 0;
            const double t0 = wall_ms();
            if (gpuRows > 0) CUDA_CHECK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
            hetero_mul(c, hA, hA, hX, dA, dA, dX, gpuRows, false);   // A^2 -> X
            hetero_mul(c, hX, hX, hY, dX, dX, dY, gpuRows, false);   // A^4 -> Y
            hetero_mul(c, hY, hX, hZ, dY, dX, dZ, gpuRows, false);   // A^6 -> Z
            hetero_mul(c, hZ, hA, hX, dZ, dA, dX, gpuRows, true);    // A^7 -> X
            const double tot = wall_ms() - t0;
            const bool ok = memcmp(hX, hRef, bytes) == 0;
            allOk &= ok; sT += tot; sG += c.gpu_ms; sC += c.cpu_ms;
            fprintf(fr, "%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%d,%d,%d\n", X, 100 - X, T, B, r, tot, c.gpu_ms,
                    c.cpu_ms, ok, c.S, ompT); fflush(fr);
            printf("CPU %3d%% / GPU %3d%% T=%3d B=%2d run %d: total %.2f ms (gpu %.2f, cpu %.2f) %s\n",
                   X, 100 - X, T, B, r, tot, c.gpu_ms, c.cpu_ms, ok ? "OK" : "MISMATCH"); fflush(stdout);
        }
        fprintf(fs, "%d %d %d %.3f %.4f %.3f %.3f %.3f%s\n", X, T, B, sT / reps, seq_ms / (sT / reps),
                sG / reps, sC / reps, seq_ms, allOk ? "" : "  # VERIFICATION FAILED");
        fflush(fs);
    }
    fclose(fr); fclose(fs);
    for (int s = 0; s < c.S; s++) cudaStreamDestroy(c.st[s]);
    cudaFree(dA); cudaFree(dX); cudaFree(dY); cudaFree(dZ);
    cudaFreeHost(hA); cudaFreeHost(hX); cudaFreeHost(hY); cudaFreeHost(hZ); free(hRef);
    return 0;
}
