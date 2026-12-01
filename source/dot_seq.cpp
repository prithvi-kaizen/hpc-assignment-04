// dot_seq.cpp -- sequential dot product (baseline + reference result)
// Usage: ./dot_seq [N=1000000000] [reps=5]
#include "common.h"

static long long dot_seq(const int* a, const int* b, size_t n) {
    long long s = 0;
    for (size_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

int main(int argc, char** argv) {
    size_t N = argc > 1 ? strtoull(argv[1], 0, 10) : 1000000000ULL;
    int reps = argc > 2 ? atoi(argv[2]) : 5;
    make_dirs();
    int *a = (int*)malloc(N * sizeof(int)), *b = (int*)malloc(N * sizeof(int));
    if (!a || !b) { fprintf(stderr, "out of memory\n"); return 1; }
    init_vector(a, N, SEED_VA); init_vector(b, N, SEED_VB);

    char path[128]; snprintf(path, sizeof path, "results/seq_dot_N%zu.txt", N);
    FILE* f = fopen(path, "w");
    fprintf(f, "# sequential dot product, N=%zu\n# run time_ms\n", N);
    double total = 0; long long r = 0;
    for (int k = 1; k <= reps; k++) {
        double t0 = wall_ms();
        r = dot_seq(a, b, N);
        double ms = wall_ms() - t0; total += ms;
        printf("[seq dot N=%zu] run %d: %.3f ms  result=%lld\n", N, k, ms, r);
        fprintf(f, "%d %.3f\n", k, ms);
    }
    fprintf(f, "# avg_ms %.3f result %lld\n", total / reps, r); fclose(f);
    save_dot_ref(N, r, total / reps);
    printf("avg %.3f ms, reference saved to %s\n", total / reps, dotref_path(N).c_str());
    free(a); free(b);
    return 0;
}
