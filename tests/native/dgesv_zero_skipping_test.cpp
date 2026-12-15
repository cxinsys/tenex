// Checks tnx_ob033::dgesv_zero_skipping against tnx_ob033::dgesv bit for bit (LU factors,
// pivots, solution, info): tree Laplacians plus a positive diagonal (the SimplePPT
// systems) with the identity and with random right-hand sides, random sparse matrices with
// and without diagonal dominance (row swaps), matrices with zero diagonals, a singular
// matrix and a dense one (where the work limit stops the replay); the solves on 1, 3 and 4
// workers. Every non-zero value must be equal; zeros may differ in sign (counted apart).
// Usage: dgesv_zero_skipping_test SEED. Prints "TOTAL <n> mismatches".
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <random>
#include <vector>

#include "openblas_native/include/openblas033_native.h"

namespace {

std::vector<double> tree_system(std::mt19937_64& rng, int n, double gamma, bool path_like) {
    std::vector<double> q(static_cast<size_t>(n) * n, 0.0);
    std::vector<int> degree(static_cast<size_t>(n), 0);
    std::vector<int> order(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) order[i] = i;
    std::shuffle(order.begin(), order.end(), rng);
    for (int t = 1; t < n; ++t) {
        const int child = order[t];
        const int parent = path_like ? order[t - 1 - static_cast<int>(rng() % std::min(t, 3))]
                                     : order[static_cast<int>(rng() % t)];
        q[child + static_cast<size_t>(parent) * n] = -2.0;
        q[parent + static_cast<size_t>(child) * n] = -2.0;
        ++degree[child];
        ++degree[parent];
    }
    std::exponential_distribution<double> weight(1.0);
    for (int i = 0; i < n; ++i) q[i + static_cast<size_t>(i) * n] = 2.0 * degree[i] + gamma * weight(rng);
    return q;
}

std::vector<double> sparse_random(std::mt19937_64& rng, int n, int per_column, bool dominant, bool zero_diag) {
    std::vector<double> q(static_cast<size_t>(n) * n, 0.0);
    std::normal_distribution<double> normal(0.0, 1.0);
    for (int j = 0; j < n; ++j)
        for (int c = 0; c < per_column; ++c) q[static_cast<int>(rng() % n) + static_cast<size_t>(j) * n] = normal(rng);
    for (int i = 0; i < n; ++i) {
        double& d = q[i + static_cast<size_t>(i) * n];
        if (zero_diag && (rng() % 7 == 0))
            d = 0.0;
        else if (dominant)
            d = 3.0 * per_column + std::fabs(normal(rng));
    }
    return q;
}

int compare(const char* name, const std::vector<double>& q, int nrhs, bool identity, std::mt19937_64& rng,
            int64_t limit, int* applied, int threads = 3) {
    const int n = static_cast<int>(std::lround(std::sqrt(static_cast<double>(q.size()))));
    std::vector<double> b(static_cast<size_t>(n) * nrhs, 0.0);
    std::normal_distribution<double> normal(0.0, 1.0);
    for (int j = 0; j < nrhs; ++j)
        for (int i = 0; i < n; ++i)
            b[i + static_cast<size_t>(j) * n] = identity ? (i == j ? 1.0 : 0.0) : (rng() % 3 ? 0.0 : normal(rng));
    std::vector<double> a1 = q, b1 = b, a2 = q, b2 = b;
    std::vector<int> p1(static_cast<size_t>(n)), p2(static_cast<size_t>(n));
    int i1 = 0, i2 = 0;
    tnx_ob033::dgesv(&n, &nrhs, a1.data(), &n, p1.data(), b1.data(), &n, &i1);
    const bool done = tnx_ob033::dgesv_zero_skipping(&n, &nrhs, a2.data(), &n, p2.data(), b2.data(), &n, &i2, limit, threads);
    int bad = 0, zero_signs = 0;
    auto same = [&](double x, double y) {
        if (std::memcmp(&x, &y, sizeof(double)) == 0) return true;
        if (x == 0.0 && y == 0.0) ++zero_signs;   // +0 and -0
        else ++bad;
        return false;
    };
    if (done) {
        ++*applied;
        if (i1 != i2 || p1 != p2) ++bad;
        for (size_t k = 0; k < a1.size(); ++k) same(a1[k], a2[k]);
        if (i1 == 0)
            for (size_t k = 0; k < b1.size(); ++k) same(b1[k], b2[k]);
    }
    std::printf("%s n=%d nrhs=%d %s mismatches=%d zero_signs=%d\n", name, n, nrhs, done ? "replayed" : "stopped",
                bad, zero_signs);
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    const uint64_t seed = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 20261113;
    std::mt19937_64 rng(seed);
    int total = 0, applied = 0;
    const int64_t unlimited = INT64_MAX;
    for (int n : {5, 17, 40, 97, 200, 389, 401, 777, 1300}) {
        total += compare("tree", tree_system(rng, n, 0.5, false), n, true, rng, unlimited, &applied);
        total += compare("path-like tree", tree_system(rng, n, 1e-3, true), n, true, rng, unlimited, &applied);
        total += compare("tree, random rhs", tree_system(rng, n, 0.5, false), 37, false, rng, unlimited, &applied);
        total += compare("tree, one rhs", tree_system(rng, n, 0.5, false), 1, false, rng, unlimited, &applied);
    }
    for (int n : {64, 300, 811}) {
        total += compare("sparse dominant", sparse_random(rng, n, 3, true, false), n, true, rng, unlimited, &applied);
        total += compare("sparse, row swaps", sparse_random(rng, n, 4, false, false), 25, false, rng, unlimited,
                         &applied);
        total += compare("sparse, zero diagonals", sparse_random(rng, n, 5, false, true), n, true, rng, unlimited,
                         &applied);
    }
    {
        std::vector<double> singular = tree_system(rng, 150, 0.5, false);
        for (int j = 0; j < 150; ++j) singular[40 + static_cast<size_t>(j) * 150] = 0.0;   // a zero row
        total += compare("singular", singular, 150, true, rng, unlimited, &applied);
    }
    total += compare("dense, limited work", sparse_random(rng, 500, 500, true, false), 500, true, rng,
                     int64_t{1} << 20, &applied);
    for (int threads : {1, 4}) {
        total += compare("tree 2909", tree_system(rng, 2909, 0.5, false), 2909, true, rng, unlimited, &applied, threads);
        total += compare("tree 1037, rhs 999", tree_system(rng, 1037, 0.5, false), 999, false, rng, unlimited, &applied,
                         threads);
    }
    std::printf("replayed %d\nTOTAL %d mismatches\n", applied, total);
    return 0;
}
