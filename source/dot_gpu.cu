// dot_gpu.cu -- Problem 2: dot product on the GPU, sweeping threads x blocks
// Usage: ./dot_gpu [N=1000000000] [reps=5] [threads=32,64,128,256] [blocks=1,2,4,8,16,32,64]
// Needs refs/dot_ref_N<N>.txt from ./dot_seq <N>.
#include "kernels.cuh"

int main(int argc, char** argv) {
    size_t N = argc > 1 ? strtoull(argv[1], 0, 10) : 1000000000ULL;
    int reps = argc > 2 ? atoi(argv[2]) : 5;
    std::vector<int> TH = parse_list(argc > 3 ? argv[3] : "32,64,128,256");
    std::vector<int> BL = parse_list(argc > 4 ? argv[4] : "1,2,4,8,16,32,64");
    make_dirs();

    int *ha, *hb, *da, *db; const size_t VB = N * sizeof(int); unsigned long long* dOut;
    CUDA_CHECK(cudaMallocHost(&ha, VB)); CUDA_CHECK(cudaMallocHost(&hb, VB));
    init_vector(ha, N, SEED_VA); init_vector(hb, N, SEED_VB);
    double seq_ms; const long long ref = load_dot_ref(N, &seq_ms);
    printf("N=%zu, sequential avg = %.3f ms, reference = %lld\n", N, seq_ms, ref);

    check_gpu_mem(2 * VB + 64, "Dot product");
    CUDA_CHECK(cudaMalloc(&da, VB)); CUDA_CHECK(cudaMalloc(&db, VB)); CUDA_CHECK(cudaMalloc(&dOut, 8));
    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    gpu_warmup();

    char p1[128], p2[128];
    snprintf(p1, sizeof p1, "results/dot_gpu_N%zu_runs.csv", N);
    snprintf(p2, sizeof p2, "results/dot_gpu_N%zu.dat", N);
    FILE* fr = open_append(p1, "threads,blocks,run,kernel_ms,total_ms,result,verified");
    FILE* fs = open_append(p2, "# threads blocks avg_kernel_ms avg_total_ms speedup_kernel speedup_total seq_ms");

    for (int T : TH) for (int B : BL) {
        double sumK = 0, sumT = 0; bool allOk = true;
        for (int r = 1; r <= reps; r++) {
            double t0 = wall_ms();
            CUDA_CHECK(cudaMemcpy(da, ha, VB, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(db, hb, VB, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dOut, 0, 8));
            CUDA_CHECK(cudaEventRecord(e0));
            dot_kernel<<<B, T>>>(da, db, N, dOut);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(e1));
            unsigned long long u; CUDA_CHECK(cudaMemcpy(&u, dOut, 8, cudaMemcpyDeviceToHost));
            double tot = wall_ms() - t0;
            float kms; CUDA_CHECK(cudaEventElapsedTime(&kms, e0, e1));
            long long res = (long long)u; bool ok = res == ref;
            allOk &= ok; sumK += kms; sumT += tot;
            fprintf(fr, "%d,%d,%d,%.4f,%.3f,%lld,%d\n", T, B, r, kms, tot, res, ok); fflush(fr);
            printf("T=%3d B=%2d run %d: kernel %.3f ms, total %.2f ms, result %lld %s\n",
                   T, B, r, kms, tot, res, ok ? "OK" : "MISMATCH");
        }
        double aK = sumK / reps, aT = sumT / reps;
        fprintf(fs, "%d %d %.4f %.3f %.4f %.4f %.3f%s\n", T, B, aK, aT, seq_ms / aK, seq_ms / aT,
                seq_ms, allOk ? "" : "  # VERIFICATION FAILED");
        fflush(fs);
    }
    fclose(fr); fclose(fs);
    cudaFree(da); cudaFree(db); cudaFree(dOut); cudaFreeHost(ha); cudaFreeHost(hb);
    return 0;
}
