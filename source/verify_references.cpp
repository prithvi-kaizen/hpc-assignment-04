#include "common.h"
#include <cblas.h>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

static uint64_t max_magnitude(const std::vector<double>& matrix) {
    double maximum = 0;
    for (double value : matrix) maximum = std::max(maximum, std::abs(value));
    return static_cast<uint64_t>(maximum);
}

static void multiply_exact(const std::vector<double>& left, uint64_t left_max,
                           const std::vector<double>& right, uint64_t right_max,
                           std::vector<double>& output, int n, const char* stage) {
    const auto bound = static_cast<unsigned __int128>(n) * left_max * right_max;
    if (bound > (uint64_t{1} << 53)) {
        throw std::runtime_error(std::string(stage) + " exceeds the exact FP64 integer range");
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0,
                left.data(), n, right.data(), n, 0.0, output.data(), n);
    std::cout << stage << " absolute partial-sum bound " << static_cast<uint64_t>(bound) << std::endl;
}

static void verify_matrix(int n, const char* path) {
    const auto size = static_cast<size_t>(n) * n;
    std::vector<double> a(size), a2(size), a3(size), a4(size);
    for (size_t index = 0; index < size; ++index) a[index] = rand_m101(SEED_MAT, index);

    multiply_exact(a, 1, a, 1, a2, n, "A^2");
    uint64_t max_row_sum = 0;
    for (int row = 0; row < n; ++row) {
        uint64_t row_sum = 0;
        const auto start = static_cast<size_t>(row) * n;
        for (int col = 0; col < n; ++col) row_sum += static_cast<uint64_t>(std::abs(a2[start + col]));
        max_row_sum = std::max(max_row_sum, row_sum);
    }
    const auto integer_bound = static_cast<unsigned __int128>(max_row_sum) * max_row_sum * max_row_sum;
    if (integer_bound > static_cast<uint64_t>(std::numeric_limits<ll>::max())) {
        throw std::runtime_error("The row-sum bound cannot certify 64-bit integer accumulation");
    }
    std::cout << "A^2 maximum absolute row sum " << max_row_sum
              << "; worst later int64 partial sum bounded by " << static_cast<uint64_t>(integer_bound)
              << std::endl;

    const auto max_a2 = max_magnitude(a2);
    multiply_exact(a2, max_a2, a, 1, a3, n, "A^3");
    multiply_exact(a2, max_a2, a2, max_a2, a4, n, "A^4");
    multiply_exact(a3, max_magnitude(a3), a4, max_magnitude(a4), a, n, "A^7");

    FILE* reference = fopen(path, "rb");
    if (!reference) throw std::runtime_error(std::string("Cannot open ") + path);
    ll reference_n;
    double reference_ms;
    if (fread(&reference_n, sizeof reference_n, 1, reference) != 1 || reference_n != n ||
        fread(&reference_ms, sizeof reference_ms, 1, reference) != 1 ||
        !std::isfinite(reference_ms) || reference_ms <= 0) {
        fclose(reference);
        throw std::runtime_error("Invalid sequential matrix-reference header");
    }

    std::vector<ll> buffer(65536);
    size_t offset = 0;
    while (offset != size) {
        const size_t count = std::min(buffer.size(), size - offset);
        if (fread(buffer.data(), sizeof(ll), count, reference) != count) {
            fclose(reference);
            throw std::runtime_error("Truncated sequential matrix reference");
        }
        for (size_t i = 0; i < count; ++i) {
            if (static_cast<ll>(a[offset + i]) != buffer[i]) {
                fclose(reference);
                throw std::runtime_error("Independent matrix verification failed at index " +
                                         std::to_string(offset + i));
            }
        }
        offset += count;
    }
    const bool clean_end = fgetc(reference) == EOF && !ferror(reference);
    fclose(reference);
    if (!clean_end) throw std::runtime_error("Unexpected data after sequential matrix reference");
    std::cout << "Verified all " << size << " matrix entries for n=" << n << std::endl;
}

static void verify_dot(const char* path) {
    constexpr size_t length = 1000000000;
    FILE* reference = fopen(path, "r");
    if (!reference) throw std::runtime_error(std::string("Cannot open ") + path);
    ll expected;
    const bool valid = fscanf(reference, "%lld", &expected) == 1;
    fclose(reference);
    if (!valid) throw std::runtime_error("Invalid sequential dot reference");

    ll result = 0;
    for (size_t i = 0; i < length; ++i) {
        result += rand_m101(SEED_VA, i) * rand_m101(SEED_VB, i);
    }
    if (result != expected) throw std::runtime_error("Independent dot verification failed");
    std::cout << "Verified dot product over " << length << " regenerated pairs: " << result << std::endl;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: verify_references dot-reference matrix-4096-reference matrix-8192-reference\n";
        return 2;
    }
    try {
        verify_dot(argv[1]);
        verify_matrix(4096, argv[2]);
        verify_matrix(8192, argv[3]);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
