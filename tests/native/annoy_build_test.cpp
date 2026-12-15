// Checks the Annoy index that the CUDA path of Monocle 3 builds itself (trajectory/monocle3_graph/annoy_build.cpp)
// against the index of the exact path, which the Annoy library builds (annoy_knn.cpp, build_self_search_indices):
// the node arrays byte for byte, the node counts and the roots. Cases: random points, clustered points of very
// different densities, points with many exact ties (duplicates and a lattice: zero margins draw their sides), a
// single point repeated (every split falls back to random sides), the smallest partitions (4 to 9 cells) and other
// seeds and tree counts; and the remainders of its draws against the % operator. Usage: annoy_build_test SEED.
// Prints "TOTAL <n> mismatches".
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "trajectory/monocle3_graph/annoy_build.h"
#include "trajectory/monocle3_graph/annoy_knn.h"

namespace {

int check(const std::vector<double>& X, int32_t n_trees, int32_t seed, const std::string& name,
          bool kept_needed = false) {
    using namespace tnx_traj::mgraph;
    const int64_t m = static_cast<int64_t>(X.size() / 2);
    std::vector<SelfSearchIndexPtr> index;
    const std::vector<tnx_traj::Status> built =
        build_self_search_indices({SelfSearchRequest{X.data(), 2, m, 1, 2, n_trees, seed}}, 1, &index);
    if (built.size() != 1 || built[0] != tnx_traj::Status::ok) {
        std::printf("%s: the library index failed\n", name.c_str());
        return 1;
    }
    const IndexNodes library = index_nodes(*index[0]);
    AnnoyTrees mine;
    if (build_annoy_trees(X.data(), m, n_trees, static_cast<uint64_t>(static_cast<int64_t>(seed)), &mine) !=
        tnx_traj::Status::ok) {
        std::printf("%s: the rebuilt index failed\n", name.c_str());
        return 1;
    }
    int bad = 0;
    if (library.node_bytes != 24 || library.node_count != mine.node_count || library.roots != mine.roots ||
        library.items != mine.items || library.leaf_capacity != mine.leaf_capacity) {
        bad = 1;
    } else {
        for (int64_t i = 0; i < library.node_count; ++i)
            if (std::memcmp(library.nodes + 24 * i, mine.nodes.data() + 24 * i, 24) != 0) ++bad;
    }
    // (the splits computed ahead: the random points must keep some and drop some, so that the test reaches both)
    if (kept_needed && (mine.speculations_kept == 0 || mine.speculations_kept == mine.speculations)) ++bad;
    std::printf("%s m=%lld trees=%d seed=%d nodes=%lld speculations=%lld kept=%lld mismatches=%d\n", name.c_str(),
                static_cast<long long>(m), n_trees, seed, static_cast<long long>(library.node_count),
                static_cast<long long>(mine.speculations), static_cast<long long>(mine.speculations_kept), bad);
    return bad;
}

// The remainders of detail::Divisor against the % operator: divisors from 1 to 2^64 - 1 (small ones, powers of
// two and their neighbors, random ones of every size) and values at the edges of their quotients.
int check_remainders(std::mt19937_64& rng) {
    std::vector<uint64_t> divisors = {1, 2, 3, 5, 7, 10, 4999, 5000, ~uint64_t{0}, ~uint64_t{0} - 1};
    for (int e = 1; e < 64; ++e) {
        const uint64_t p = uint64_t{1} << e;
        divisors.push_back(p - 1);
        divisors.push_back(p);
        divisors.push_back(p + 1);
    }
    for (int i = 0; i < 2000; ++i) divisors.push_back((rng() >> (rng() % 64)) | 1);
    int bad = 0;
    for (const uint64_t d : divisors) {
        const tnx_traj::mgraph::detail::Divisor by(d);
        std::vector<uint64_t> values = {0, 1, d - 1, d, ~uint64_t{0}, ~uint64_t{0} - 1, ~uint64_t{0} / d * d,
                                        ~uint64_t{0} / d * d - 1};
        if (d < ~uint64_t{0}) values.push_back(d + 1);
        for (int i = 0; i < 200; ++i) values.push_back(rng());
        for (int i = 0; i < 50; ++i) {
            const uint64_t most = ~uint64_t{0} / d;   // (the largest quotient; every value for d = 1)
            const uint64_t q = most == ~uint64_t{0} ? rng() : rng() % (most + 1);
            values.push_back(q * d);
            if (q * d > 0) values.push_back(q * d - 1);
        }
        for (const uint64_t a : values)
            if (by.remainder(a) != a % d) ++bad;
    }
    std::printf("remainders divisors=%zu mismatches=%d\n", divisors.size(), bad);
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    const uint64_t seed = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 20261128;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 3.0);
    int total = 0;
    {
        std::vector<double> X(2 * 5000);
        for (auto& v : X) v = normal(rng);
        total += check(X, 50, 42, "random", true);
        total += check(X, 7, 3, "random few trees");
        total += check(X, 50, -5, "random negative seed");
    }
    {
        // clusters of very different spreads (deep, unbalanced trees)
        std::vector<double> X;
        for (int c = 0; c < 6; ++c) {
            const double cx = normal(rng) * 10, cy = normal(rng) * 10, s = c % 2 ? 1e-4 : 1.0;
            for (int i = 0; i < 700 * (c + 1); ++i) {
                X.push_back(cx + s * normal(rng));
                X.push_back(cy + s * normal(rng));
            }
        }
        total += check(X, 50, 42, "clusters");
    }
    {
        // duplicates: every point four times
        std::vector<double> X;
        for (int i = 0; i < 800; ++i) {
            const double a = normal(rng), b = normal(rng);
            for (int c = 0; c < 4; ++c) {
                X.push_back(a);
                X.push_back(b);
            }
        }
        total += check(X, 50, 42, "duplicates");
    }
    {
        // a lattice: margins that are exactly zero
        const int side = 40;
        std::vector<double> X;
        for (int i = 0; i < side * side; ++i) {
            X.push_back(static_cast<double>(i % side));
            X.push_back(static_cast<double>(i / side));
        }
        total += check(X, 50, 42, "lattice");
    }
    {
        // one point repeated: no split separates them (random sides)
        std::vector<double> X;
        for (int i = 0; i < 300; ++i) {
            X.push_back(1.5);
            X.push_back(-2.0);
        }
        total += check(X, 50, 42, "one point");
    }
    for (int m = 4; m <= 9; ++m) {
        std::vector<double> X(static_cast<size_t>(2 * m));
        for (auto& v : X) v = normal(rng);
        total += check(X, 50, 42, "small " + std::to_string(m));
    }
    total += check_remainders(rng);
    std::printf("TOTAL %d mismatches\n", total);
    return 0;
}
