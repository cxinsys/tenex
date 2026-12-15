// step_down_bonferroni (trajectory/principal_graph/partition_stats.cpp) against the Holm
// adjustment written with std::stable_sort, bit for bit: random p-values with many ties,
// both zeros, NaN entries (left as they are), values above 1 after scaling, out aliasing
// p, and families of 0, 1 and up to 2,000,000 values.
// Usage: holm_order_test SEED. Prints "TOTAL <n> mismatches".
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "trajectory/principal_graph/partition_stats.h"

namespace {

void holm_stable_sort(const double* p, int64_t n, double* out) {
    std::vector<int64_t> order;
    for (int64_t i = 0; i < n; ++i)
        if (!std::isnan(p[i])) order.push_back(i);
    std::vector<double> values(p, p + n);
    if (out != p) std::memcpy(out, p, static_cast<size_t>(n) * sizeof(double));
    const int64_t family = static_cast<int64_t>(order.size());
    if (family <= 1) return;
    std::stable_sort(order.begin(), order.end(),
                     [&values](int64_t a, int64_t b) { return values[a] < values[b]; });
    double running = 0.0;
    for (int64_t rank = 0; rank < family; ++rank) {
        const int64_t position = order[rank];
        const double scaled = static_cast<double>(family - rank) * values[position];
        running = (rank == 0) ? scaled : ((running > scaled) ? running : scaled);
        out[position] = (running > 1.0) ? 1.0 : running;
    }
}

int compare(const std::vector<double>& p, bool alias) {
    const int64_t n = static_cast<int64_t>(p.size());
    std::vector<double> expected(p.size(), 7.0), actual(p.size(), 7.0);
    holm_stable_sort(p.data(), n, expected.data());
    if (alias) {
        actual = p;
        tnx_traj::ppt::step_down_bonferroni(actual.data(), n, actual.data());
    } else {
        tnx_traj::ppt::step_down_bonferroni(p.data(), n, actual.data());
    }
    return std::memcmp(expected.data(), actual.data(), p.size() * sizeof(double)) == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::mt19937_64 rng(argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 20261113);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    int total = 0;
    const int64_t sizes[] = {0, 1, 2, 3, 17, 1000, 65537, 300000, 2000000};
    for (int64_t n : sizes)
        for (int variant = 0; variant < 4; ++variant) {
            std::vector<double> p(static_cast<size_t>(n));
            for (auto& v : p) {
                double u = unit(rng);
                if (variant == 1) u = std::floor(u * 50.0) / 50.0;          // many ties
                if (variant == 2) u = std::ldexp(u, -static_cast<int>(rng() % 900));  // tiny values
                const uint64_t r = rng() % 1000;
                if (variant == 3 && r < 5) u = std::nan("");
                if (r == 7) u = 0.0;
                if (r == 8) u = -0.0;
                if (r == 9) u = 1.0;
                v = u;
            }
            const int bad = compare(p, false) + compare(p, true);
            if (bad) std::printf("n=%lld variant=%d mismatches=%d\n", static_cast<long long>(n), variant, bad);
            total += bad;
        }
    std::printf("TOTAL %d mismatches\n", total);
    return 0;
}
