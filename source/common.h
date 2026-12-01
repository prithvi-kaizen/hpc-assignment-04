// common.h -- shared helpers for Assignment 4 (CPU + GPU programs)
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <sstream>
#include <algorithm>
#include <sys/time.h>
#include <sys/stat.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef long long ll;   // matrix element type (A^7 entries need 64 bits)

#ifdef __CUDACC__
#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) {          \
    fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(e_),           \
            __FILE__, __LINE__); exit(1); } } while (0)
#endif

// ---------- timing (CPU side: gettimeofday, as required) ----------
static inline double wall_ms() {
    struct timeval tv; gettimeofday(&tv, NULL);
    return tv.tv_sec * 1e3 + tv.tv_usec * 1e-3;
}

// ---------- deterministic random values in {-1,0,1} ----------
// Counter-based hash (splitmix64), so every program (seq, GPU, hetero) builds
// exactly the same matrix/vectors for the same seed, and init can be parallel.
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
static inline int rand_m101(uint64_t seed, uint64_t i) {
    return (int)(splitmix64(seed * 0xD1B54A32D192ED03ULL + i) % 3ULL) - 1;
}

static const uint64_t SEED_MAT = 2026, SEED_VA = 11, SEED_VB = 22;

static inline void init_matrix(ll* A, int n, uint64_t seed) {           // not timed
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)n * n; i++) A[i] = rand_m101(seed, (uint64_t)i);
}
static inline void init_vector(int* v, size_t n, uint64_t seed) {     // not timed
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)n; i++) v[i] = rand_m101(seed, (uint64_t)i);
}

// ---------- CPU matrix multiply (row-major), rows [r0, r1) of C = A*B ----------
// Cache-blocked i-k-j loop. par=false -> sequential baseline,
// par=true -> OpenMP (used for the CPU share in the heterogeneous version).
static inline void matmul_cpu(const ll* A, const ll* B, ll* C, int n, int r0, int r1, bool par) {
    if (r1 <= r0) return;
    const int IB = 16, KB = 256, JB = 512;
    const int nIB = (r1 - r0 + IB - 1) / IB, nJB = (n + JB - 1) / JB;
    #pragma omp parallel for collapse(2) schedule(dynamic, 1) if (par)
    for (int bi = 0; bi < nIB; bi++)
        for (int bj = 0; bj < nJB; bj++) {
            const int i0 = r0 + bi * IB, i1 = std::min(i0 + IB, r1);
            const int j0 = bj * JB, j1 = std::min(j0 + JB, n);
            for (int i = i0; i < i1; i++)
                memset(C + (size_t)i * n + j0, 0, (size_t)(j1 - j0) * sizeof(ll));
            for (int k0 = 0; k0 < n; k0 += KB) {
                const int k1 = std::min(k0 + KB, n);
                for (int i = i0; i < i1; i++) {
                    ll* c = C + (size_t)i * n;
                    const ll* a = A + (size_t)i * n;
                    for (int k = k0; k < k1; k++) {
                        const ll aik = a[k];
                        const ll* b = B + (size_t)k * n;
                        for (int j = j0; j < j1; j++) c[j] += aik * b[j];
                    }
                }
            }
        }
}

// A^7 with 4 multiplications: A2=A*A, A4=A2*A2, A6=A4*A2, A7=A6*A.
// Buffers X,Y,Z are scratch; the result ends up in X (returned).
static inline ll* matpow7_cpu(const ll* A, ll* X, ll* Y, ll* Z, int n, bool par) {
    matmul_cpu(A, A, X, n, 0, n, par);   // X = A^2
    matmul_cpu(X, X, Y, n, 0, n, par);   // Y = A^4
    matmul_cpu(Y, X, Z, n, 0, n, par);   // Z = A^6
    matmul_cpu(Z, A, X, n, 0, n, par);   // X = A^7
    return X;
}

// ---------- reference files written by the sequential programs ----------
static inline void make_dirs() { mkdir("refs", 0755); mkdir("results", 0755); }

static inline std::string matref_path(int n) {
    char b[128]; snprintf(b, sizeof b, "refs/matpow_ref_n%d.bin", n); return b;
}
static inline void save_mat_ref(int n, double seq_ms, const ll* R) {
    FILE* f = fopen(matref_path(n).c_str(), "wb");
    if (!f) { perror("save ref"); exit(1); }
    long long nn = n; fwrite(&nn, sizeof nn, 1, f); fwrite(&seq_ms, sizeof seq_ms, 1, f);
    fwrite(R, sizeof(ll), (size_t)n * n, f); fclose(f);
}
// returns seq time (ms) and fills R; exits if the file is missing
static inline double load_mat_ref(int n, ll* R) {
    FILE* f = fopen(matref_path(n).c_str(), "rb");
    if (!f) { fprintf(stderr, "Missing %s -- run ./matpow_seq %d first.\n", matref_path(n).c_str(), n); exit(1); }
    long long nn; double ms;
    if (fread(&nn, sizeof nn, 1, f) != 1 || nn != n || fread(&ms, sizeof ms, 1, f) != 1 ||
        fread(R, sizeof(ll), (size_t)n * n, f) != (size_t)n * n) { fprintf(stderr, "Bad ref file\n"); exit(1); }
    fclose(f); return ms;
}

static inline std::string dotref_path(size_t N) {
    char b[128]; snprintf(b, sizeof b, "refs/dot_ref_N%zu.txt", N); return b;
}
static inline void save_dot_ref(size_t N, long long r, double seq_ms) {
    FILE* f = fopen(dotref_path(N).c_str(), "w"); fprintf(f, "%lld %.6f\n", r, seq_ms); fclose(f);
}
static inline long long load_dot_ref(size_t N, double* seq_ms) {
    FILE* f = fopen(dotref_path(N).c_str(), "r"); long long r;
    if (!f || fscanf(f, "%lld %lf", &r, seq_ms) != 2) {
        fprintf(stderr, "Missing %s -- run ./dot_seq %zu first.\n", dotref_path(N).c_str(), N); exit(1); }
    fclose(f); return r;
}

// ---------- CLI helpers ----------
static inline std::vector<int> parse_list(const char* s) {
    std::vector<int> v; std::stringstream ss(s); std::string t;
    while (std::getline(ss, t, ',')) if (!t.empty()) v.push_back(atoi(t.c_str()));
    return v;
}
static inline bool file_exists(const std::string& p) { struct stat st; return stat(p.c_str(), &st) == 0; }
// open for append, writing a header line if the file is new
static inline FILE* open_append(const std::string& p, const char* header) {
    bool fresh = !file_exists(p);
    FILE* f = fopen(p.c_str(), "a");
    if (!f) { perror(p.c_str()); exit(1); }
    if (fresh) fprintf(f, "%s\n", header);
    return f;
}
