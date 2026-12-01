// dot_hetero.cu -- Problem 3(b): dot product with CPU (OpenMP) + GPU (CUDA streams)
// The first Y% of the elements go to the GPU, the last X% to the CPU cores.
// The GPU part is split into chunks, one per stream; each stream copies its chunk
// host->device and runs the kernel on it, so copies of one chunk overlap with
// kernels of another, and everything overlaps with the OpenMP reduction on the CPU.
//
// Usage: ./dot_hetero [N=1000000000] [reps=5] [cpu_pct_list=0,10,...,100]
//                     [threads_list=256] [blocks_list=64] [streams=4] [tag=split]
//   blocks = TOTAL blocks on the GPU, divided over the streams.
#include "kernels.cuh"

int main(int argc, char** argv) {
    size_t N = argc > 1 ? strtoull(argv[1], 0, 10) : 1000000000ULL;
    int reps = argc > 2 ? atoi(argv[2]) : 5;
    std::vector<int> PCT = parse_list(argc > 3 ? argv[3] : "0,10,20,30,40,50,60,70,80,90,100");
    std::vector<int> TH  = parse_list(argc > 4 ? argv[4] : "256");
    std::vector<int> BL  = parse_list(argc > 5 ? argv[5] : "64");
    int S = argc > 6 ? atoi(argv[6]) : 4;
    const char* tag = argc > 7 ? argv[7] : "split";
    make_dirs();
    int ompT = 1;
#ifdef _OPENMP
    ompT = omp_get_max_threads();
#endif

    const size_t VB = N * sizeof(int);
    int *ha, *hb, *da, *db; unsigned long long* dOut;
    CUDA_CHECK(cudaMallocHost(&ha, VB)); CUDA_CHECK(cudaMallocHost(&hb, VB));
    init_vector(ha, N, SEED_VA); init_vector(hb, N, SEED_VB);
    double seq_ms; const long long ref = load_dot_ref(N, &seq_ms);
    printf("N=%zu seq=%.3f ms ref=%lld | %d streams | CPU %d OpenMP threads\n", N, seq_ms, ref, S, ompT);
    check_gpu_mem(2 * VB + 64, "Dot product");
    CUDA_CHECK(cudaMalloc(&da, VB)); CUDA_CHECK(cudaMalloc(&db, VB)); CUDA_CHECK(cudaMalloc(&dOut, 8));
    cudaStream_t* st = new cudaStream_t[S];
    for (int s = 0; s < S; s++) CUDA_CHECK(cudaStreamCreate(&st[s]));
    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    gpu_warmup();

    char p1[160], p2[160];
    snprintf(p1, sizeof p1, "results/dot_hetero_N%zu_%s_runs.csv", N, tag);
    snprintf(p2, sizeof p2, "results/dot_hetero_N%zu_%s.dat", N, tag);
    FILE* fr = open_append(p1, "cpu_pct,gpu_pct,threads,blocks,run,total_ms,gpu_ms,cpu_ms,result,verified,streams,omp_threads");
    FILE* fs = open_append(p2, "# cpu_pct threads blocks avg_total_ms speedup avg_gpu_ms avg_cpu_ms seq_ms");

    for (int X : PCT) for (int T : TH) for (int B : BL) {
        const size_t cpuN = (size_t)((double)N * X / 100.0);
        const size_t gpuN = N - cpuN;
        const int used = std::min(S, B);                  // never more streams than blocks
        // chunk size: multiple of 256 ints so every chunk pointer stays 16-byte aligned
        const size_t chunk = ((gpuN + used - 1) / used + 255) / 256 * 256;
        double sT = 0, sG = 0, sC = 0; bool allOk = true;
        for (int r = 1; r <= reps; r++) {
            float gms = 0;
            const double t0 = wall_ms();
            if (gpuN > 0) {
                CUDA_CHECK(cudaEventRecord(e0, 0));
                CUDA_CHECK(cudaMemsetAsync(dOut, 0, 8, 0));
                int s = 0;
                for (size_t off = 0; off < gpuN; off += chunk, s++) {
                    const size_t len = std::min(chunk, gpuN - off);
                    const int b = B / used + (s < B % used ? 1 : 0);
                    CUDA_CHECK(cudaMemcpyAsync(da + off, ha + off, len * sizeof(int), cudaMemcpyHostToDevice, st[s]));
                    CUDA_CHECK(cudaMemcpyAsync(db + off, hb + off, len * sizeof(int), cudaMemcpyHostToDevice, st[s]));
                    dot_kernel<<<b, T, 0, st[s]>>>(da + off, db + off, len, dOut);
                    CUDA_CHECK(cudaGetLastError());
                }
                CUDA_CHECK(cudaEventRecord(e1, 0));
            }
            // CPU share (overlaps with the GPU streams)
            const double c0 = wall_ms();
            long long cpuSum = 0;
            #pragma omp parallel for reduction(+ : cpuSum) schedule(static)
            for (long long i = (long long)gpuN; i < (long long)N; i++) cpuSum += ha[i] * hb[i];
            const double cms = wall_ms() - c0;

            long long gpuSum = 0;
            if (gpuN > 0) {
                unsigned long long u;
                CUDA_CHECK(cudaMemcpy(&u, dOut, 8, cudaMemcpyDeviceToHost));   // waits for the GPU
                CUDA_CHECK(cudaEventElapsedTime(&gms, e0, e1));
                gpuSum = (long long)u;
            }
            const long long res = gpuSum + cpuSum;
            const double tot = wall_ms() - t0;
            const bool ok = res == ref;
            allOk &= ok; sT += tot; sG += gms; sC += cms;
            fprintf(fr, "%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%lld,%d,%d,%d\n", X, 100 - X, T, B, r, tot, gms, cms,
                    res, ok, S, ompT); fflush(fr);
            printf("CPU %3d%% / GPU %3d%% T=%3d B=%2d run %d: total %.3f ms (gpu %.3f, cpu %.3f) result %lld %s\n",
                   X, 100 - X, T, B, r, tot, gms, cms, res, ok ? "OK" : "MISMATCH");
        }
        fprintf(fs, "%d %d %d %.3f %.4f %.3f %.3f %.3f%s\n", X, T, B, sT / reps, seq_ms / (sT / reps),
                sG / reps, sC / reps, seq_ms, allOk ? "" : "  # VERIFICATION FAILED");
        fflush(fs);
    }
    fclose(fr); fclose(fs);
    for (int s = 0; s < S; s++) cudaStreamDestroy(st[s]);
    cudaFree(da); cudaFree(db); cudaFree(dOut); cudaFreeHost(ha); cudaFreeHost(hb);
    return 0;
}
