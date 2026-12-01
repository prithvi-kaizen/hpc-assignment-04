// matpow_gpu.cu -- Problem 1: A^7 on the GPU, sweeping threads x blocks
// Usage: ./matpow_gpu <n> [reps=5] [threads=32,64,128,256] [blocks=1,2,4,8,16,32,64]
// Needs refs/matpow_ref_n<n>.bin from ./matpow_seq <n>.
// Output: results/matpow_gpu_n<n>_runs.csv  (every run)
//         results/matpow_gpu_n<n>.dat       (averages + speedup, for gnuplot)
#include "kernels.cuh"

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 4096;
    int reps = argc > 2 ? atoi(argv[2]) : 5;
    std::vector<int> TH = parse_list(argc > 3 ? argv[3] : "32,64,128,256");
    std::vector<int> BL = parse_list(argc > 4 ? argv[4] : "1,2,4,8,16,32,64");
    make_dirs();

    const size_t N2 = (size_t)n * n, bytes = N2 * sizeof(ll);
    ll *hA, *hOut, *hRef = (ll*)malloc(bytes);
    CUDA_CHECK(cudaMallocHost(&hA, bytes));      // pinned -> fast copies
    CUDA_CHECK(cudaMallocHost(&hOut, bytes));
    init_matrix(hA, n, SEED_MAT);
    const double seq_ms = load_mat_ref(n, hRef);
    printf("n=%d, sequential avg = %.2f ms\n", n, seq_ms);

    check_gpu_mem(4 * bytes, "A^7");
    ll *dA, *dX, *dY, *dZ;
    CUDA_CHECK(cudaMalloc(&dA, bytes)); CUDA_CHECK(cudaMalloc(&dX, bytes));
    CUDA_CHECK(cudaMalloc(&dY, bytes)); CUDA_CHECK(cudaMalloc(&dZ, bytes));
    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    gpu_warmup();

    char p1[128], p2[128];
    snprintf(p1, sizeof p1, "results/matpow_gpu_n%d_runs.csv", n);
    snprintf(p2, sizeof p2, "results/matpow_gpu_n%d.dat", n);
    FILE* fr = open_append(p1, "threads,blocks,run,kernel_ms,total_ms,verified");
    FILE* fs = open_append(p2, "# threads blocks avg_kernel_ms avg_total_ms speedup_kernel speedup_total seq_ms");

    for (int T : TH) for (int B : BL) {
        double sumK = 0, sumT = 0; bool allOk = true;
        for (int r = 1; r <= reps; r++) {
            double t0 = wall_ms();
            CUDA_CHECK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaEventRecord(e0));
            launch_matmul(T, B, dA, dA, dX, n, 0, n);   // A^2
            launch_matmul(T, B, dX, dX, dY, n, 0, n);   // A^4
            launch_matmul(T, B, dY, dX, dZ, n, 0, n);   // A^6
            launch_matmul(T, B, dZ, dA, dX, n, 0, n);   // A^7
            CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaMemcpy(hOut, dX, bytes, cudaMemcpyDeviceToHost));
            double tot = wall_ms() - t0;
            float kms; CUDA_CHECK(cudaEventElapsedTime(&kms, e0, e1));
            bool ok = memcmp(hOut, hRef, bytes) == 0;
            allOk &= ok; sumK += kms; sumT += tot;
            fprintf(fr, "%d,%d,%d,%.3f,%.3f,%d\n", T, B, r, kms, tot, ok); fflush(fr);
            printf("T=%3d B=%2d run %d: kernel %.2f ms, total %.2f ms  %s\n",
                   T, B, r, kms, tot, ok ? "OK" : "MISMATCH"); fflush(stdout);
        }
        double aK = sumK / reps, aT = sumT / reps;
        fprintf(fs, "%d %d %.3f %.3f %.4f %.4f %.3f%s\n", T, B, aK, aT, seq_ms / aK, seq_ms / aT,
                seq_ms, allOk ? "" : "  # VERIFICATION FAILED");
        fflush(fs);
        printf("  -> avg kernel %.2f ms, speedup %.2fx (kernel) / %.2fx (incl. copies)\n",
               aK, seq_ms / aK, seq_ms / aT);
    }
    fclose(fr); fclose(fs);
    cudaFree(dA); cudaFree(dX); cudaFree(dY); cudaFree(dZ);
    cudaFreeHost(hA); cudaFreeHost(hOut); free(hRef);
    return 0;
}
