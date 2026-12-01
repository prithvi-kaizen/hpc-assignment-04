// matpow_seq.cpp -- sequential A^7 (baseline + reference result for verification)
// Usage: ./matpow_seq <n> [reps=5]
// Writes refs/matpow_ref_n<n>.bin (result + average time) and results/seq_matpow_n<n>.txt
#include "common.h"

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 4096;
    int reps = argc > 2 ? atoi(argv[2]) : 5;
    make_dirs();
    size_t bytes = (size_t)n * n * sizeof(ll);
    ll *A = (ll*)malloc(bytes), *X = (ll*)malloc(bytes), *Y = (ll*)malloc(bytes), *Z = (ll*)malloc(bytes);
    if (!A || !X || !Y || !Z) { fprintf(stderr, "out of memory\n"); return 1; }
    init_matrix(A, n, SEED_MAT);

    char path[128]; snprintf(path, sizeof path, "results/seq_matpow_n%d.txt", n);
    FILE* f = fopen(path, "w");
    fprintf(f, "# sequential A^7, n=%d\n# run time_ms\n", n);
    double total = 0; ll* R = nullptr;
    for (int r = 1; r <= reps; r++) {
        double t0 = wall_ms();
        R = matpow7_cpu(A, X, Y, Z, n, false);
        double ms = wall_ms() - t0;
        total += ms;
        printf("[seq matpow n=%d] run %d: %.2f ms\n", n, r, ms); fflush(stdout);
        fprintf(f, "%d %.3f\n", r, ms);
    }
    double avg = total / reps;
    long long chk = 0; for (size_t i = 0; i < (size_t)n * n; i++) chk += R[i];
    fprintf(f, "# avg_ms %.3f  checksum %lld  A7[0][0] %lld\n", avg, chk, R[0]);
    fclose(f);
    printf("avg %.2f ms, checksum(sum of A^7) = %lld, A7[0][0] = %lld\n", avg, chk, R[0]);
    save_mat_ref(n, avg, R);
    printf("reference saved to %s\n", matref_path(n).c_str());
    free(A); free(X); free(Y); free(Z);
    return 0;
}
