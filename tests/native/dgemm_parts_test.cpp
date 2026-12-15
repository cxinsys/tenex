// Checks of the TENEX extensions of the native OpenBLAS 0.3.33 reproduction
// (tenex/csrc/openblas_native) against its full calls, bit for bit:
//   * dgemm_nn_part: rows, columns and K panel ranges of a product assembled
//     piece by piece equal dgemm("N", "N") of the whole product;
//   * dgemm_nn_chain_rows: the rows below it are one FMA chain per K panel;
//   * dgesv_threads: the solve with 1..4 workers equals dgesv.
// Usage: dgemm_parts_test CASES SEED. Prints "TOTAL <n> mismatches".
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "openblas_native/include/openblas033_native.h"

namespace {

bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

std::vector<double> random_matrix(std::mt19937_64& rng, int64_t n, double scale) {
    std::normal_distribution<double> normal(0.0, scale);
    std::vector<double> v(static_cast<size_t>(n));
    for (auto& x : v) x = normal(rng);
    return v;
}

// Panel starts of the inner dimension k, in increasing order (k ends the list).
std::vector<int64_t> panel_starts(int64_t k) {
    std::vector<int64_t> starts{0};
    for (int64_t l = 1; l <= k; ++l) {
        const int64_t s = tnx_ob033::dgemm_k_panel_floor(k, l);
        if (s != starts.back()) starts.push_back(s);
    }
    if (starts.back() != k) starts.push_back(k);
    return starts;
}

int check_gemm(std::mt19937_64& rng, int64_t m, int64_t n, int64_t k) {
    const int lda = static_cast<int>(m + 3), ldb = static_cast<int>(k + 1), ldc = static_cast<int>(m + 2);
    std::vector<double> a = random_matrix(rng, static_cast<int64_t>(lda) * k, 1.0);
    std::vector<double> b = random_matrix(rng, static_cast<int64_t>(ldb) * n, 1.0);
    const double alpha = (rng() & 1) ? 1.0 : -0.75;
    std::vector<double> full(static_cast<size_t>(ldc) * n, 7.0);
    const int mi = static_cast<int>(m), ni = static_cast<int>(n), ki = static_cast<int>(k);
    const double zero = 0.0;
    tnx_ob033::dgemm("N", "N", &mi, &ni, &ki, &alpha, a.data(), &lda, b.data(), &ldb, &zero, full.data(),
                     &ldc, 1, 1);
    if (!tnx_ob033::dgemm_nn_takes_driver(m, n, k)) return 0;
    const std::vector<int64_t> starts = panel_starts(k);
    int bad = 0;
    // (0) the rows below dgemm_nn_chain_rows, on the first 30 and the last 13 columns
    // (12-column tiles and the columns after them): C = fma(acc, alpha, C) per panel,
    // acc one FMA chain from +0.
    const int64_t chain_rows = tnx_ob033::dgemm_nn_chain_rows(m, n, k);
    if (chain_rows < m - 7 || chain_rows > m) return 1000;
    for (int64_t j = 0; j < n; ++j) {
        if (j >= 30 && j < n - 13) continue;
        for (int64_t i = 0; i < chain_rows; ++i) {
            double cij = 0.0;
            for (size_t p = 0; p + 1 < starts.size(); ++p) {
                double acc = 0.0;
                for (int64_t l = starts[p]; l < starts[p + 1]; ++l)
                    acc = std::fma(a[static_cast<size_t>(i + l * lda)], b[static_cast<size_t>(l + j * ldb)], acc);
                cij = std::fma(acc, alpha, cij);
            }
            if (std::memcmp(&cij, &full[static_cast<size_t>(i + j * ldc)], sizeof(double)) != 0) ++bad;
        }
    }
    // (1) row ranges of random sizes, all panels in one call
    // (2) column ranges, the panels in random groups, in increasing order
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<double> parts(static_cast<size_t>(ldc) * n, -3.0);
        if (pass == 0) {
            for (int64_t r0 = 0; r0 < m;) {
                const int64_t r1 = std::min<int64_t>(m, r0 + 1 + static_cast<int64_t>(rng() % 211));
                if (!tnx_ob033::dgemm_nn_part(m, n, k, alpha, a.data() + r0, lda, b.data(), ldb,
                                              parts.data() + r0, ldc, r0, r1, 0, n, 0, k))
                    return 1000;
                r0 = r1;
            }
        } else {
            for (int64_t c0 = 0; c0 < n;) {
                const int64_t c1 = std::min<int64_t>(n, c0 + 1 + static_cast<int64_t>(rng() % 29));
                for (size_t p = 0; p + 1 < starts.size();) {
                    const size_t q = std::min(starts.size() - 1, p + 1 + static_cast<size_t>(rng() % 3));
                    const int64_t k0 = starts[p], k1 = starts[q];
                    if (!tnx_ob033::dgemm_nn_part(m, n, k, alpha, a.data() + k0 * lda, lda,
                                                  b.data() + k0 + c0 * ldb, ldb, parts.data() + c0 * ldc,
                                                  ldc, 0, m, c0, c1, k0, k1))
                        return 1000;
                    p = q;
                }
                c0 = c1;
            }
        }
        for (int64_t j = 0; j < n; ++j)
            for (int64_t i = 0; i < m; ++i) {
                const size_t p = static_cast<size_t>(i + j * ldc);
                if (std::memcmp(&full[p], &parts[p], sizeof(double)) != 0) ++bad;
            }
    }
    return bad;
}

int check_gesv(std::mt19937_64& rng, int n, int nrhs) {
    std::vector<double> a0 = random_matrix(rng, static_cast<int64_t>(n) * n, 1.0);
    for (int i = 0; i < n; ++i) a0[static_cast<size_t>(i + i * n)] += (rng() & 1) ? 0.0 : 2.0 * n;
    std::vector<double> b0 = random_matrix(rng, static_cast<int64_t>(n) * nrhs, 1.0);
    std::vector<double> a1 = a0, b1 = b0;
    std::vector<int> piv1(static_cast<size_t>(n));
    int info1 = 0;
    tnx_ob033::dgesv(&n, &nrhs, a1.data(), &n, piv1.data(), b1.data(), &n, &info1);
    int bad = 0;
    for (int threads : {1, 2, 3, 4}) {
        std::vector<double> a2 = a0, b2 = b0;
        std::vector<int> piv2(static_cast<size_t>(n));
        int info2 = 0;
        tnx_ob033::dgesv_threads(&n, &nrhs, a2.data(), &n, piv2.data(), b2.data(), &n, &info2, threads);
        if (info1 != info2 || piv1 != piv2 || !same_bits(a1, a2) || !same_bits(b1, b2)) ++bad;
    }
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    const int cases = argc > 1 ? std::atoi(argv[1]) : 40;
    const uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 20261113;
    std::mt19937_64 rng(seed);
    int total = 0;
    // Shapes of SimplePPT (d = 2) and general ones: tails of 4/2/1 rows, 12-column
    // tiles, several K panels (with the halved last panels) and column blocks.
    const int64_t fixed[][3] = {{53714, 400, 2}, {600, 2909, 2}, {2, 3000, 1131},
                                {2, 517, 4000},  {455, 600, 7},  {389, 1301, 3},
                                {197, 4500, 2},  {16, 70000, 1}, {201, 120, 1500}};
    for (const auto& s : fixed) {
        const int bad = check_gemm(rng, s[0], s[1], s[2]);
        std::printf("gemm m=%lld n=%lld k=%lld mismatches=%d\n", static_cast<long long>(s[0]),
                    static_cast<long long>(s[1]), static_cast<long long>(s[2]), bad);
        total += bad;
    }
    for (int c = 0; c < cases; ++c) {
        const int64_t m = 1 + static_cast<int64_t>(rng() % 900);
        const int64_t n = 1 + static_cast<int64_t>(rng() % 700);
        const int64_t k = 1 + static_cast<int64_t>(rng() % 1600);
        total += check_gemm(rng, m, n, k);
    }
    const int solves[][2] = {{40, 40}, {197, 197}, {450, 450}, {820, 820}, {300, 37}, {512, 25}};
    for (const auto& s : solves) {
        const int bad = check_gesv(rng, s[0], s[1]);
        std::printf("gesv n=%d nrhs=%d mismatches=%d\n", s[0], s[1], bad);
        total += bad;
    }
    std::printf("TOTAL %d mismatches\n", total);
    return 0;
}
