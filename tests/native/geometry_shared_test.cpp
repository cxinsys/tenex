// Comparison of the shared host/device code of tenex/csrc/slingshot_geometry with the host
// implementations it follows, bit for bit:
//   reference_solve.h  with tnx_ob034 (dlange, dgesv, dgecon, dgemm) on random covariance
//                         sums (well conditioned, near singular, rank deficient, extreme
//                         scales);
//   cluster_graph.h    with tnx_traj::mst (endpoint_constraint, slingshot_lineages_outgroup)
//                         on random symmetric matrices with ties, endpoints, starts and
//                         the three omega modes: statuses, messages, floors, trees, gains
//                         and lineages.
// usage: geometry_shared_test <solve cases> <graph cases> <seed>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <random>
#include <string>
#include <vector>

#include "openblas_native/include/openblas034_native.h"
#include "slingshot_geometry/cluster_graph.h"
#include "slingshot_geometry/reference_solve.h"
#include "trajectory/cluster_tree/cluster_tree.h"

namespace sg = tnx_pt::slingshot_geometry;

static uint64_t bits(double v) {
    uint64_t b;
    std::memcpy(&b, &v, 8);
    return b;
}

template <class T>
struct Aligned {
    T* p = nullptr;
    explicit Aligned(size_t n) {
        p = static_cast<T*>(std::aligned_alloc(64, ((n * sizeof(T) + 63) / 64) * 64 + 64));
        std::memset(p, 0, ((n * sizeof(T) + 63) / 64) * 64);
    }
    ~Aligned() { std::free(p); }
};

static long solve_cases(int cases, std::mt19937_64& rng) {
    long mismatches = 0, singular = 0, below = 0, ok_count = 0;
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    const int dims[] = {1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 15, 16, 17, 20, 24, 31, 33, 40, 50,
                        64, 65, 70, 100, 130, 257, 300};
    for (int t = 0; t < cases; ++t) {
        const int d = dims[t % (sizeof(dims) / sizeof(dims[0]))];
        if (d > 130 && t % 9 != 0) continue;
        const int kind = static_cast<int>((t / 27) % 6);
        // covariance sum: B B^T scaled, with variants
        std::vector<double> s(static_cast<size_t>(d) * d, 0.0), delta(d);
        const int rank = kind == 2 ? std::max(1, d / 2) : d + 3;
        std::vector<double> b(static_cast<size_t>(d) * rank);
        for (auto& x : b) x = u(rng);
        double scale = 1.0;
        if (kind == 3) scale = 1e-290;
        if (kind == 4) scale = 1e280;
        for (int i = 0; i < d; ++i)
            for (int j = 0; j <= i; ++j) {
                double acc = 0.0;
                for (int r = 0; r < rank; ++r) acc += b[i * rank + r] * b[j * rank + r];
                acc *= scale;
                if (kind == 1 && i != j) acc *= 0.999999999;   // near singular
                s[j * d + i] = acc;
                s[i * d + j] = acc;
            }
        if (kind == 5)
            for (int i = 0; i < d; ++i) s[i * d + i] = (i % 3 == 0) ? 0.0 : s[i * d + i];
        for (auto& x : delta) x = u(rng) * (kind == 4 ? 1e140 : 1.0);
        // tnx_ob034, 64-byte aligned buffers
        Aligned<double> f1(d * d), inv1(d * d), work1(4 * d), nw(d), left1(d);
        Aligned<int> piv1(d), iw1(d);
        std::memcpy(f1.p, s.data(), sizeof(double) * d * d);
        for (int i = 0; i < d; ++i) inv1.p[i * d + i] = 1.0;
        const char one = '1';
        const double norm1 = tnx_ob034::dlange(&one, &d, &d, f1.p, &d, nw.p, 1);
        int info1 = 0;
        tnx_ob034::dgesv(&d, &d, f1.p, &d, piv1.p, inv1.p, &d, &info1);
        double rc1 = 0.0, q1 = 0.0;
        int cinfo1 = 0;
        if (info1 == 0) {
            tnx_ob034::dgecon(&one, &d, f1.p, &d, &norm1, &rc1, work1.p, iw1.p, &cinfo1, 1);
            const char nn = 'N';
            const double alpha = 1.0, beta = 0.0;
            const int ione = 1;
            tnx_ob034::dgemm(&nn, &nn, &ione, &d, &d, &alpha, delta.data(), &ione, inv1.p, &d,
                             &beta, left1.p, &ione, 1, 1);
            tnx_ob034::dgemm(&nn, &nn, &ione, &ione, &d, &alpha, left1.p, &ione, delta.data(), &d,
                             &beta, &q1, &ione, 1, 1);
        }
        // shared code
        Aligned<double> f2(d * d), inv2(d * d), idiag(d), work2(4 * d), left2(d);
        Aligned<int32_t> piv2(d), iw2(d);
        std::memcpy(f2.p, s.data(), sizeof(double) * d * d);
        sg::PairWork w{f2.p, inv2.p, idiag.p, work2.p, left2.p, piv2.p, iw2.p};
        double rc2 = 0.0, dist2 = 0.0;
        int32_t detail = 0;
        const int32_t st = sg::reference_pair_solve(d, delta.data(), w, &rc2, &dist2, &detail);
        bool bad = false;
        if (info1 > 0) {
            bad = !(st == sg::kPairExactlySingular && detail == info1);
            ++singular;
        } else {
            bad = std::memcmp(f1.p, f2.p, sizeof(double) * d * d) != 0 ||
                  std::memcmp(inv1.p, inv2.p, sizeof(double) * d * d) != 0 ||
                  std::memcmp(piv1.p, piv2.p, sizeof(int) * d) != 0 || bits(rc1) != bits(rc2);
            if (cinfo1 != 0) {
                bad = bad || st != sg::kPairConditionFailed;
            } else if (std::isfinite(rc1)) {
                const double dist1 = std::sqrt(q1);
                bad = bad || ((rc1 < DBL_EPSILON) != (st == sg::kPairBelowEpsilon));
                if (st == sg::kPairOk) bad = bad || bits(dist1) != bits(dist2);
                if (rc1 < DBL_EPSILON) ++below;
                if (st == sg::kPairOk) ++ok_count;
            }
        }
        if (bad) {
            ++mismatches;
            if (mismatches < 10)
                std::printf("solve mismatch case %d d=%d kind=%d info=%d status=%d rc %a %a\n", t, d,
                            kind, info1, st, rc1, rc2);
        }
    }
    std::printf("solve: %d cases, %ld zero pivots, %ld below epsilon, %ld ok, %ld mismatches\n",
                cases, singular, below, ok_count, mismatches);
    return mismatches;
}

// Sequence of the Slingshot driver with the host modules: endpoint constraint of the
// geometry floor, lineage step, components.
struct Expected {
    int stage = 0;       // 0 ok, 1 endpoints, 2 lineages
    int status = 0;
    std::string message;
    std::vector<double> topology;
    tnx_traj::mst::LineageResult lineage;
    std::vector<int64_t> components;
    std::vector<std::string> warnings;
};

static std::vector<int64_t> component_ids(const std::vector<std::vector<int64_t>>& adjacency) {
    const int64_t n = static_cast<int64_t>(adjacency.size());
    std::vector<int64_t> components(n, -1);
    int64_t component = 0;
    for (int64_t first = 0; first < n; ++first) {
        if (components[first] >= 0) continue;
        std::queue<int64_t> pending;
        pending.push(first);
        components[first] = component;
        while (!pending.empty()) {
            const int64_t current = pending.front();
            pending.pop();
            for (const int64_t neighbor : adjacency[current]) {
                if (components[neighbor] >= 0) continue;
                components[neighbor] = component;
                pending.push(neighbor);
            }
        }
        ++component;
    }
    return components;
}

static const char* message_text(int64_t m) {
    switch (m) {
        case sg::kGraphMessageInvalidArguments: return "invalid arguments";
        case sg::kGraphMessageFiniteNonNegative: return "distance entries must be finite and non-negative";
        case sg::kGraphMessageEndpointRange: return "endpoint out of range";
        case sg::kGraphMessageNoSolvableTree:
            return "no cluster tree has every requested end cluster as a leaf. Request fewer end clusters";
        case sg::kGraphMessageNoPositive: return "no positive distance";
        case sg::kGraphMessageNaN:
            return "cluster weight matrix contains NaN. Give a finite weight for every cluster pair (0 means no edge)";
        case sg::kGraphMessageNoEdges:
            return "cluster weight matrix has no non-zero entry, so the cluster graph has no edge to build a tree from";
        case sg::kGraphMessageOmegaRange: return "omega outside the supported range";
        case sg::kGraphMessageNonfiniteWeight: return "non-finite tree weight";
        default: return "";
    }
}

static long graph_cases(int cases, std::mt19937_64& rng) {
    long mismatches = 0, failures = 0, outgroup_cases = 0, endpoint_cases = 0;
    for (int t = 0; t < cases; ++t) {
        const int64_t k = 2 + static_cast<int64_t>(rng() % 12);
        // Distances: small integer grid (ties) or continuous, with some exact zeros.
        std::vector<double> raw(k * k, 0.0);
        const int style = static_cast<int>(rng() % 4);
        for (int64_t i = 0; i < k; ++i)
            for (int64_t j = 0; j < i; ++j) {
                double v;
                if (style == 0) v = static_cast<double>(1 + rng() % 4);
                else if (style == 1) v = std::ldexp(static_cast<double>(rng() % 1000000 + 1), -17);
                else if (style == 2) v = (rng() % 5 == 0) ? 0.0 : static_cast<double>(1 + rng() % 3) * 0.1;
                else v = std::sqrt(static_cast<double>(rng() % 97 + 1));
                raw[i * k + j] = raw[j * k + i] = v;
            }
        if (t % 97 == 0) std::fill(raw.begin(), raw.end(), 0.0);
        std::vector<double> floored(k * k);
        sg::floor_distances(k, raw.data(), floored.data());
        std::vector<int64_t> starts, ends;
        if (rng() % 2) starts.push_back(static_cast<int64_t>(rng() % k));
        const int nends = static_cast<int>(rng() % 4);
        for (int i = 0; i < nends; ++i) ends.push_back(static_cast<int64_t>(rng() % k));
        const int omega_mode = static_cast<int>(rng() % 3);
        double omega = 0.0;
        if (omega_mode == 1) omega = (rng() % 4 == 0) ? 0.0 : static_cast<double>(1 + rng() % 4) * 0.7;
        const double omega_scale = (rng() % 2) ? 1.5 : 3.0;
        if (!ends.empty()) ++endpoint_cases;
        if (omega_mode) ++outgroup_cases;
        // host modules
        Expected ex;
        ex.topology = floored;
        tnx_traj::Diagnostics diag;
        if (!ends.empty()) {
            const tnx_traj::Status s = tnx_traj::mst::endpoint_constraint(
                floored.data(), k, ends.data(), static_cast<int64_t>(ends.size()),
                omega_mode != 0 || k == 2, ex.topology.data(), &diag);
            if (s != tnx_traj::Status::ok) {
                ex.stage = 1;
                ex.status = static_cast<int>(s);
                ex.message = diag.message;
            }
        }
        if (ex.stage == 0) {
            tnx_traj::Diagnostics d2;
            const tnx_traj::Status s = tnx_traj::mst::slingshot_lineages_outgroup(
                raw.data(), k, starts.data(), static_cast<int64_t>(starts.size()), ends.data(),
                static_cast<int64_t>(ends.size()), omega_mode, omega, omega_scale, &ex.lineage, &d2);
            ex.warnings = d2.warnings;
            if (s != tnx_traj::Status::ok) {
                ex.stage = 2;
                ex.status = static_cast<int>(s);
                ex.message = d2.message;
            } else {
                std::vector<std::vector<int64_t>> adjacency(k);
                for (int64_t v = 0; v < std::min<int64_t>(k, ex.lineage.tree.adjacency.size()); ++v)
                    adjacency[v] = ex.lineage.tree.adjacency[v];
                ex.components = component_ids(adjacency);
            }
        }
        // shared code
        sg::GraphArguments args{k, starts.data(), static_cast<int64_t>(starts.size()), ends.data(),
                                static_cast<int64_t>(ends.size()), omega_mode, omega, omega_scale};
        const int64_t end_pairs = sg::graph_end_pair_capacity(args);
        const sg::GraphLayout layout = sg::graph_layout(k, end_pairs);
        Aligned<unsigned char> base(static_cast<size_t>(layout.bytes));
        sg::GraphWork w = sg::bind_graph_work(base.p, k, end_pairs);
        std::vector<double> topology(k * k), gains(k);
        std::vector<int64_t> edges(2 * k), components(k), paths(k * k), lengths(k);
        sg::GraphOutput out{topology.data(), edges.data(), gains.data(), components.data(),
                            paths.data(), lengths.data()};
        sg::GraphControl c{};
        sg::GraphScalars sc{};
        sg::graph_phase_tree(args, raw.data(), floored.data(), w, c, sc, out);
        for (int64_t e = 0; e < c.tree_edges; ++e) sg::graph_phase_gain(e, k, w, c, w.prim);
        sg::graph_phase_lineages(args, floored.data(), w, c, sc, out);
        bool bad = false;
        std::string why;
        if (ex.stage != 0) {
            ++failures;
            bad = !(c.stage == ex.stage && c.status == ex.status && ex.message == message_text(c.message));
            if (bad) why = "failure differs: " + ex.message + " / " + message_text(c.message);
        } else if (c.status != 0) {
            bad = true;
            why = std::string("unexpected failure ") + message_text(c.message) + " stage " +
                  std::to_string(c.stage);
        } else {
            if (std::memcmp(topology.data(), ex.topology.data(), sizeof(double) * k * k) != 0) {
                bad = true;
                why += " topology";
            }
            const auto& tree = ex.lineage.tree;
            if (static_cast<int64_t>(tree.edges.size()) != c.edge_count) {
                bad = true;
                why += " edge count";
            } else {
                for (size_t i = 0; i < tree.edges.size(); ++i)
                    if (tree.edges[i].first != edges[2 * i] || tree.edges[i].second != edges[2 * i + 1] ||
                        bits(ex.lineage.gains[i]) != bits(gains[i])) {
                        bad = true;
                        why += " edge/gain " + std::to_string(i);
                        break;
                    }
            }
            if (static_cast<int64_t>(ex.lineage.lineages.size()) != c.lineage_count) {
                bad = true;
                why += " lineage count";
            } else {
                for (size_t l = 0; l < ex.lineage.lineages.size(); ++l) {
                    const auto& p = ex.lineage.lineages[l];
                    if (static_cast<int64_t>(p.size()) != lengths[l]) {
                        bad = true;
                        why += " lineage length";
                        break;
                    }
                    for (size_t q = 0; q < p.size(); ++q)
                        if (p[q] != paths[l * k + q]) {
                            bad = true;
                            why += " lineage path";
                            break;
                        }
                }
            }
            if (ex.components != components) {
                bad = true;
                why += " components";
            }
            if ((c.asymmetric != 0) != !ex.warnings.empty()) {
                bad = true;
                why += " warning";
            }
        }
        if (bad) {
            ++mismatches;
            if (mismatches < 10)
                std::printf("graph mismatch case %d k=%lld omega_mode=%d ends=%zu: %s\n", t,
                            static_cast<long long>(k), omega_mode, ends.size(), why.c_str());
        }
    }
    std::printf("graph: %d cases, %ld endpoint cases, %ld outgroup cases, %ld expected failures, "
                "%ld mismatches\n", cases, endpoint_cases, outgroup_cases, failures, mismatches);
    return mismatches;
}

int main(int argc, char** argv) {
    const int solve = argc > 1 ? std::atoi(argv[1]) : 2000;
    const int graph = argc > 2 ? std::atoi(argv[2]) : 20000;
    std::mt19937_64 rng(argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 12345);
    const long a = solve_cases(solve, rng);
    const long b = graph_cases(graph, rng);
    std::printf("TOTAL %ld mismatches\n", a + b);
    return (a + b) == 0 ? 0 : 1;
}
