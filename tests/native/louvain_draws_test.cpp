// Prints the draws and the levels of the Louvain clustering of connect_tips (trajectory/louvain_rng/louvain_rng.cpp)
// on several graphs, one line each: the uniforms drawn, the vertex count and the sweeps of every level, the bits of
// every modularity, a digest of the memberships and of the state after. The test builds it with and without SSE2
// (the search of the neighboring communities four at a time, and its scalar form) and compares the lines. Graphs:
// the connection graphs of random and clustered points (each cell with its 25 nearest, as connect_tips), a graph whose
// vertices have more neighboring communities than the short list holds, duplicate edges and self-loops.
// Usage: louvain_draws_test SEED, or louvain_draws_test scope (the size limits of the draws, within_scope,
// at their edges: one line of 0 and 1).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "trajectory/louvain_rng/louvain_rng.h"

namespace {

using Edges = std::vector<std::pair<int32_t, int32_t>>;

uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v;
    return h * 1099511628211ULL;
}

// each point with its k nearest points (brute force), one-based
Edges nearest_graph(const std::vector<double>& x, int64_t k) {
    const int64_t n = static_cast<int64_t>(x.size() / 2);
    Edges edges;
    std::vector<std::pair<double, int64_t>> d(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            const double a = x[2 * i] - x[2 * j], b = x[2 * i + 1] - x[2 * j + 1];
            d[static_cast<size_t>(j)] = {a * a + b * b, j};
        }
        std::partial_sort(d.begin(), d.begin() + k + 1, d.end());
        for (int64_t r = 1; r <= k; ++r)
            edges.emplace_back(static_cast<int32_t>(i + 1), static_cast<int32_t>(d[static_cast<size_t>(r)].second + 1));
    }
    return edges;
}

void run(const std::string& name, int64_t n, const Edges& edges, int32_t seed) {
    tnx_traj::reference_rng::RngState state;
    tnx_traj::reference_rng::RngState::from_seed(seed, &state);
    int64_t used = 0;
    tnx_traj::louvain::Trace trace;
    const tnx_traj::Status st = tnx_traj::louvain::advance_state_traced(n, edges, &state, &used, &trace);
    uint64_t h = 1469598103934665603ULL;
    for (const auto& level : trace.memberships)
        for (const int32_t c : level) h = mix(h, static_cast<uint32_t>(c));
    int32_t words[626];
    state.to_vector(words);
    for (const int32_t w : words) h = mix(h, static_cast<uint32_t>(w));
    std::printf("%s status=%d uniforms=%lld levels", name.c_str(), static_cast<int>(st), static_cast<long long>(used));
    for (size_t l = 0; l < trace.level_sizes.size(); ++l)
        std::printf(" %lld:%lld", static_cast<long long>(trace.level_sizes[l]), static_cast<long long>(trace.sweeps[l]));
    std::printf(" modularity");
    for (const double q : trace.modularity) {
        uint64_t bits = 0;
        std::memcpy(&bits, &q, sizeof bits);
        std::printf(" %016llx", static_cast<unsigned long long>(bits));
    }
    std::printf(" digest %016llx\n", static_cast<unsigned long long>(h));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "scope") {
        using tnx_traj::louvain::within_scope;
        const int64_t vertices = int64_t{1} << 24;
        const uint64_t edges = uint64_t{1} << 40;
        std::printf("%d %d %d %d\n", within_scope(vertices, 0), within_scope(vertices + 1, 0), within_scope(1, edges),
                    within_scope(1, edges + 1));
        return 0;
    }
    const uint64_t seed = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 20261128;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    {
        std::vector<double> x(2 * 3000);
        for (auto& v : x) v = normal(rng);
        const Edges edges = nearest_graph(x, 25);
        run("random", 3000, edges, 7);
        run("random seed 1", 3000, edges, 1);
    }
    {
        std::vector<double> x;
        for (int c = 0; c < 8; ++c) {
            const double cx = 8 * normal(rng), cy = 8 * normal(rng);
            for (int i = 0; i < 400; ++i) {
                x.push_back(cx + normal(rng));
                x.push_back(cy + normal(rng));
            }
        }
        run("clusters", static_cast<int64_t>(x.size() / 2), nearest_graph(x, 25), 7);
    }
    {
        // Exercise more neighboring communities than the short list holds.
        // Map engine output to the reference graph's vertex IDs explicitly.
        // std::uniform_int_distribution uses different mappings in libc++ and libstdc++.
        constexpr int32_t n = 1500;
        constexpr uint64_t bucket = std::mt19937_64::max() / n + 1;
        Edges edges;
        for (int32_t i = 1; i <= n; ++i)
            for (int r = 0; r < 30; ++r) edges.emplace_back(i, 1 + static_cast<int32_t>(rng() / bucket));
        run("dense random", n, edges, 7);
    }
    {
        // a ring of cliques with repeated edges and self-loops
        const int32_t cliques = 60, size = 12;
        Edges edges;
        for (int32_t c = 0; c < cliques; ++c) {
            const int32_t base = c * size;
            for (int32_t a = 1; a <= size; ++a)
                for (int32_t b = a + 1; b <= size; ++b) edges.emplace_back(base + a, base + b);
            edges.emplace_back(base + 1, base + 1);
            edges.emplace_back(base + 2, base + 3);
            edges.emplace_back(base + size, (base + size) % (cliques * size) + 1);
        }
        run("cliques", cliques * size, edges, 7);
    }
    return 0;
}
