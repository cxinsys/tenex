// Checks the self search of the exact Monocle 3 path (trajectory/monocle3_graph/annoy_knn.cpp:
// queries in Morton order with a stamped visited set, on 1 and 4 threads) against Annoy's
// own get_nns_by_vector on an index built with the same calls, bit for bit: neighbors,
// distances and counts. Cases: random points, points with many exact ties (duplicates and
// a lattice), and points beyond the binary32 range (infinite and NaN distances).
// Usage: annoy_query_test SEED. Prints "TOTAL <n> mismatches".
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "trajectory/monocle3_graph/annoy_knn.h"

#ifndef NO_MANUAL_VECTORIZATION
#define NO_MANUAL_VECTORIZATION 1
#endif
#include "third_party/annoy/kissrandom.h"
#include "third_party/annoy/annoylib.h"

namespace {

using Index = Annoy::AnnoyIndex<int32_t, float, Annoy::Euclidean, Annoy::Kiss64Random,
                                Annoy::AnnoyIndexSingleThreadedBuildPolicy>;

int check(const std::vector<double>& X, int64_t d, int64_t m, int64_t k, int64_t search_k, int32_t n_trees,
          int32_t seed, const char* name) {
    Index index(static_cast<int>(d));
    index.set_seed(static_cast<uint64_t>(static_cast<int64_t>(seed)));
    std::vector<float> row(static_cast<size_t>(d));
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t z = 0; z < d; ++z) row[z] = static_cast<float>(X[z + i * d]);
        index.add_item(static_cast<int32_t>(i), row.data());
    }
    index.build(n_trees);
    int bad = 0;
    for (int64_t threads : {1, 4}) {
        tnx_traj::mgraph::SelfSearch search;
        const tnx_traj::Status st =
            tnx_traj::mgraph::self_search(X.data(), d, m, k, search_k, n_trees, seed, threads, &search);
        if (st != tnx_traj::Status::ok) return 1000;
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t z = 0; z < d; ++z) row[z] = static_cast<float>(X[z + i * d]);
            std::vector<int32_t> items;
            std::vector<float> dists;
            index.get_nns_by_vector(row.data(), static_cast<size_t>(k), static_cast<int>(search_k), &items, &dists);
            const int64_t found = std::min<int64_t>(k, static_cast<int64_t>(items.size()));
            if (search.found[i] != found) {
                ++bad;
                continue;
            }
            for (int64_t j = 0; j < found; ++j) {
                const double dist = static_cast<double>(dists[j]);
                if (search.idx[i + j * m] != items[j] + 1 ||
                    std::memcmp(&search.dist[i + j * m], &dist, sizeof(double)) != 0)
                    ++bad;
            }
        }
    }
    std::printf("%s m=%lld k=%lld mismatches=%d\n", name, static_cast<long long>(m), static_cast<long long>(k), bad);
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    const uint64_t seed = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 20261113;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 3.0);
    int total = 0;
    {
        const int64_t m = 3000;
        std::vector<double> X(static_cast<size_t>(2 * m));
        for (auto& v : X) v = normal(rng);
        total += check(X, 2, m, 26, 2500, 50, 42, "random");
    }
    {
        // duplicates: every point four times (equal distances, ties broken by item)
        const int64_t m = 2400;
        std::vector<double> X(static_cast<size_t>(2 * m));
        for (int64_t i = 0; i < m / 4; ++i) {
            const double a = normal(rng), b = normal(rng);
            for (int64_t c = 0; c < 4; ++c) {
                X[static_cast<size_t>(2 * (4 * i + c))] = a;
                X[static_cast<size_t>(2 * (4 * i + c) + 1)] = b;
            }
        }
        total += check(X, 2, m, 26, 2500, 50, 42, "duplicates");
    }
    {
        // a lattice: many points at exactly equal distances
        const int64_t side = 50, m = side * side;
        std::vector<double> X(static_cast<size_t>(2 * m));
        for (int64_t i = 0; i < m; ++i) {
            X[static_cast<size_t>(2 * i)] = static_cast<double>(i % side);
            X[static_cast<size_t>(2 * i + 1)] = static_cast<double>(i / side);
        }
        total += check(X, 2, m, 26, 2500, 50, 42, "lattice");
        total += check(X, 2, m, 10, 300, 7, 3, "lattice few trees");
    }
    {
        // a few coordinates beyond the binary32 range: infinite and NaN distances
        const int64_t m = 1500;
        std::vector<double> X(static_cast<size_t>(2 * m));
        for (auto& v : X) v = normal(rng);
        for (int64_t i = 0; i < 40; ++i) X[static_cast<size_t>((i * 37) % (2 * m))] = (i % 2 ? 1.0 : -1.0) * 1e39;
        total += check(X, 2, m, 26, 2500, 50, 42, "beyond binary32");
    }
    std::printf("TOTAL %d mismatches\n", total);
    return 0;
}
