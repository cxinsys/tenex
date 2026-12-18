// Monocle 3 learn_graph + order_cells with the heavy stages on a device (monocle3_device.h).
//
// Adapted from Monocle 3 1.4.27 (R/learn_graph.R: learn_graph, multi_component_RGE,
// calc_principal_graph, connect_tips, prune_tree, project2MST; R/order_cells.R: order_cells)
// (MIT license); notice below.
//
//   MIT License. YEAR: 2019. COPYRIGHT HOLDER: Cole Trapnell (monocle3 DESCRIPTION:
//   "License: MIT + file LICENSE").
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this
//   software and associated documentation files (the "Software"), to deal in the Software
//   without restriction, including without limitation the rights to use, copy, modify,
//   merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
//   permit persons to whom the Software is furnished to do so, subject to the following
//   conditions: The above copyright notice and this permission notice shall be included in
//   all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS",
//   WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
//   WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
//   NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
//   IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// The estimate of the condition of the center update (inverse_norm_estimate) follows the iteration of
// DLACN2 of LAPACK 3.12.0 (modified BSD; Univ. of Tennessee, Univ. of California Berkeley, Univ. of
// Colorado Denver; see tenex/csrc/third_party/lapack/LICENSE and THIRD_PARTY_NOTICES, entry 3), with
// the solves along the spanning tree.
//
// The partition loop, the k-means initialization, the loop closure (connect_tips with the
// Louvain draws), the pruning and the ordering are the steps of the exact pipeline
// (monocle3_pipeline.cpp), called with the same arguments and their draws in the same order, so
// the random stream is the same; the steps that do not depend on each other overlap on host
// threads (run_device), with their statuses and diagnostics in the order of the exact path. The
// stages that work on every cell run on the engine.
#include "monocle3_device.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <system_error>
#include <thread>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <tuple>
#include <unordered_map>

#include "../elementary/elementary.h"
#include "../cluster_tree/cluster_tree.h"
#include "../principal_graph/matrix_ops.h"
#include "../principal_graph/partition_stats.h"
#include "../principal_graph/simpleppt.h"
#include "../curve/curve_reductions.h"
#include "../reference_rng/graph_initialization.h"
#include "../../thread_group.h"
#include "../common/host_arithmetic.h"
#include "../common/host_loops.h"
#include "annoy_build.h"
#include "binary32.h"
#include "monocle3_scope.h"
#if defined(TNX_TRAJ_WITH_LOUVAIN)
#include "../louvain_rng/louvain_rng.h"
#endif

// The stage marks of a profiling build, which force-includes a stage clock that defines TNX_M3_STAGE (the
// wall-clock time since the previous mark, under the name of the stage that ends); nothing otherwise.
#ifndef TNX_M3_STAGE
#define TNX_M3_STAGE(name) ((void)0)
#define TNX_M3_STAGE_REPORT() ((void)0)
#endif

namespace tnx_traj::mgraph::device {
namespace {

constexpr int64_t kMonocleNnK = 25;      // learn_graph nn.k default
constexpr int32_t kNTrees = 50;           // Monocle's Annoy n_trees default
constexpr int32_t kAnnoySeed = 42;        // Monocle's Annoy seed default
constexpr double kZeroExponent = -746.0;  // a weight with a lower exponent is +0 (simpleppt.cpp)

constexpr const char* k_empty_graph_message =
    "SimplePPT: all squared distances between the principal points are zero, so their "
    "spanning tree has no edge";
constexpr const char* k_single_point_message =
    "SimplePPT needs at least two principal points, got one";

std::string y_name(int64_t k) { return "Y_" + std::to_string(k + 1); }

bool all_finite(const double* x, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(x[i])) return false;
    return true;
}

Status unsupported(Diagnostics* diagnostics, std::string message) {
    if (diagnostics) diagnostics->message = std::move(message);
    return Status::unsupported;
}

// The principal graph of one partition: the non-zero pairs of T (K x K), vertex ids shifted
// by offset (the upper catalog of the exact pipeline).
void append_tree_edges(const double* T, int64_t K, int64_t offset,
                       std::vector<std::pair<int64_t, int64_t>>* edges) {
    for (int64_t i = 0; i < K; ++i)
        for (int64_t j = i + 1; j < K; ++j)
            if (T[i + j * K] != 0.0 || T[j + i * K] != 0.0) edges->emplace_back(offset + i, offset + j);
}

// Elimination of Q = 2 (diag(degree) - W) + gamma diag(col_p) along a forest W: the vertices
// of each tree in breadth-first order from its least vertex, eliminated from the last one
// (leaves first) into their parents. Q is diagonally dominant (off-diagonal -2 on the edges,
// diagonal 2 degree + gamma col_p), so this order needs no pivoting, and its Schur
// complements stay diagonally dominant.
struct TreeElimination {
    int64_t K = 0;
    std::vector<int64_t> order;     // vertices, each tree in breadth-first order
    std::vector<int64_t> parent;    // -1 for a root
    std::vector<double> diagonal;   // Q_vv
    std::vector<double> pivot;      // pivots after the elimination
    double norm1 = 0.0;             // 1-norm of Q
    int64_t zero_pivot = -1;        // position (one-based, elimination order) of a zero pivot
    bool finite = true;

    // Y = Q^-1 R for one right-hand side (in place).
    void solve(double* r) const {
        for (int64_t t = K - 1; t >= 0; --t) {
            const int64_t v = order[t], p = parent[v];
            if (p >= 0) r[p] = r[p] + (2.0 / pivot[v]) * r[v];
        }
        for (int64_t t = 0; t < K; ++t) {
            const int64_t v = order[t], p = parent[v];
            r[v] = (p >= 0 ? r[v] + 2.0 * r[p] : r[v]) / pivot[v];
        }
    }
};

// false when the edges are not those of a forest.
bool eliminate(const std::vector<TreeEdge>& tree, const double* col_p, int64_t K, double gamma, TreeElimination* e) {
    e->K = K;
    std::vector<std::vector<int64_t>> adj(static_cast<size_t>(K));
    const int64_t edges = static_cast<int64_t>(tree.size());
    for (const TreeEdge& edge : tree) {
        if (edge.first < 0 || edge.second >= K || edge.first >= edge.second) return false;
        adj[edge.first].push_back(edge.second);
        adj[edge.second].push_back(edge.first);
    }
    e->diagonal.assign(static_cast<size_t>(K), 0.0);
    for (int64_t j = 0; j < K; ++j) {
        std::sort(adj[j].begin(), adj[j].end());
        if (std::adjacent_find(adj[j].begin(), adj[j].end()) != adj[j].end()) return false;
        const double left = 2.0 * static_cast<double>(adj[j].size());
        const double right = gamma * col_p[j];
        e->diagonal[j] = left + right;
    }
    // 1-norm: the largest column sum of |Q| (|diagonal| + 2 per edge).
    e->norm1 = 0.0;
    for (int64_t j = 0; j < K; ++j)
        e->norm1 = std::max(e->norm1, std::fabs(e->diagonal[j]) + 2.0 * static_cast<double>(adj[j].size()));
    e->order.clear();
    e->order.reserve(static_cast<size_t>(K));
    e->parent.assign(static_cast<size_t>(K), -2);
    int64_t components = 0;
    for (int64_t s = 0; s < K; ++s) {
        if (e->parent[s] != -2) continue;
        ++components;
        e->parent[s] = -1;
        const size_t start = e->order.size();
        e->order.push_back(s);
        for (size_t h = start; h < e->order.size(); ++h) {
            const int64_t u = e->order[h];
            for (int64_t w : adj[u])
                if (e->parent[w] == -2) {
                    e->parent[w] = u;
                    e->order.push_back(w);
                }
        }
    }
    if (edges != K - components) return false;   // a cycle: not a forest
    e->pivot = e->diagonal;
    e->zero_pivot = -1;
    e->finite = all_finite(e->diagonal.data(), e->diagonal.size());
    for (int64_t t = K - 1; t >= 0; --t) {
        const int64_t v = e->order[t], p = e->parent[v];
        if (e->pivot[v] == 0.0) {
            if (e->zero_pivot < 0) e->zero_pivot = K - t;
            continue;
        }
        if (p >= 0) e->pivot[p] = e->pivot[p] - 4.0 / e->pivot[v];
    }
    if (!all_finite(e->pivot.data(), e->pivot.size())) e->finite = false;
    return true;
}

double norm1(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += std::fabs(x);
    return s;
}

// Hager's estimate of ||Q^-1||_1 (the iteration of DLACN2 of LAPACK 3.12.0 for a symmetric
// matrix, with its alternating-sign test vector; notice in the header).
double inverse_norm_estimate(const TreeElimination& e) {
    const int64_t n = e.K;
    std::vector<double> x(static_cast<size_t>(n), 1.0 / static_cast<double>(n));
    e.solve(x.data());
    if (n == 1) return std::fabs(x[0]);
    double estimate = norm1(x);
    std::vector<double> sign(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) sign[i] = x[i] >= 0.0 ? 1.0 : -1.0;
    std::vector<double> z(sign);
    e.solve(z.data());
    int64_t j = 0;
    for (int64_t i = 1; i < n; ++i)
        if (std::fabs(z[i]) > std::fabs(z[j])) j = i;
    for (int iteration = 2; iteration <= 5; ++iteration) {
        std::fill(x.begin(), x.end(), 0.0);
        x[j] = 1.0;
        e.solve(x.data());
        const double previous = estimate;
        estimate = norm1(x);
        bool same = true;
        for (int64_t i = 0; i < n; ++i) {
            const double s = x[i] >= 0.0 ? 1.0 : -1.0;
            if (s != sign[i]) same = false;
            sign[i] = s;
        }
        if (same || estimate <= previous) break;
        z = sign;
        e.solve(z.data());
        const int64_t last = j;
        j = 0;
        for (int64_t i = 1; i < n; ++i)
            if (std::fabs(z[i]) > std::fabs(z[j])) j = i;
        if (std::fabs(z[last]) == std::fabs(z[j])) break;
    }
    double alternate = 1.0;
    for (int64_t i = 0; i < n; ++i) {
        x[i] = alternate * (1.0 + static_cast<double>(i) / static_cast<double>(n - 1));
        alternate = -alternate;
    }
    e.solve(x.data());
    const double test = 2.0 * norm1(x) / static_cast<double>(3 * n);
    return std::max(estimate, test);
}

// The tail of C^T C of the exact path (ProductTail) for the points C (2 x K, column-major): the rows from
// dgemm_nn_chain_rows on, formed by dgemm_nn_part (the elements of the one-call product), where the level-3
// driver takes the product. internal_error when the BLAS lacks those pieces (run_device requires them), when the
// tail is longer than kTailRows (not a tail of the driver) or dgemm_nn_part refuses it.
Status product_tail(const tnx_traj::ppt::BlasLapack& blas, const double* C, int64_t K, ProductTail* out) {
    out->first = K;
    out->count = 0;
    out->dot.clear();
    if (blas.dgemm_nn_part == nullptr || blas.dgemm_nn_takes_driver == nullptr || blas.dgemm_nn_chain_rows == nullptr)
        return Status::internal_error;
    if (K > std::numeric_limits<int>::max() || !blas.dgemm_nn_takes_driver(K, K, 2)) return Status::ok;
    const int64_t first = blas.dgemm_nn_chain_rows(K, K, 2);
    if (first >= K) return Status::ok;
    const int64_t count = K - first;
    if (first < 0 || count > kTailRows) return Status::internal_error;
    std::vector<double> rows(static_cast<size_t>(2 * count));   // the rows [first, K) of C^T, count x 2 column-major
    for (int64_t q = 0; q < count; ++q) {
        rows[q] = C[2 * (first + q)];
        rows[q + count] = C[2 * (first + q) + 1];
    }
    out->dot.assign(static_cast<size_t>(count * K), 0.0);
    if (!blas.dgemm_nn_part(K, K, 2, 1.0, rows.data(), count, C, 2, out->dot.data(), count, first, K, 0, K, 0, 2))
        return Status::internal_error;
    out->first = first;
    out->count = count;
    return Status::ok;
}

// The cost matrix of SimplePPT as the exact path forms it (simpleppt.cpp): C^T C of its BLAS (the level-3 driver
// by row ranges where it takes the product, its operands checked first; else matrix_product), then
// (norm_c[j] + norm_c[i]) - 2 p, every cost checked; unsupported where the exact path stops. work: K x K
// column-major.
Status exact_cost_matrix(const tnx_traj::ppt::BlasLapack& blas, const double* C, const double* norm_c, int64_t K,
                         std::vector<double>* work) {
    std::vector<double> c_t(static_cast<size_t>(2 * K));
    work->assign(static_cast<size_t>(K) * static_cast<size_t>(K), 0.0);
    for (int64_t k = 0; k < K; ++k) {
        c_t[k] = C[2 * k];
        c_t[k + K] = C[2 * k + 1];
    }
    const bool level3 = blas.dgemm_nn_part != nullptr && blas.dgemm_nn_takes_driver != nullptr &&
                        K <= std::numeric_limits<int>::max() && blas.dgemm_nn_takes_driver(K, K, 2);
    if (level3) {
        if (!all_finite(c_t.data(), c_t.size()) || !all_finite(C, static_cast<size_t>(2 * K)))
            return Status::unsupported;
        // (row ranges of 64: the elements of the one-call product, as the ranges of the threads of the exact path)
        for (int64_t r0 = 0; r0 < K; r0 += 64)
            blas.dgemm_nn_part(K, K, 2, 1.0, c_t.data() + r0, K, C, 2, work->data() + r0, K, r0,
                               std::min<int64_t>(K, r0 + 64), 0, K, 0, 2);
    } else {
        const Status st = tnx_traj::ppt::matrix_product(blas, c_t.data(), K, 2, C, K, work->data());
        if (st != Status::ok) return st;
    }
    for (int64_t j = 0; j < K; ++j)
        for (int64_t i = 0; i < K; ++i) {
            const size_t p = static_cast<size_t>(i + j * K);
            (*work)[p] = (norm_c[j] + norm_c[i]) - 2.0 * (*work)[p];
            if (!std::isfinite((*work)[p])) return Status::unsupported;
        }
    return Status::ok;
}

// The forest of tnx_traj::mst for the dense cost matrix `work` (K x K in `layout`, lower catalog), with the
// reference error of the exact path for a matrix without a non-zero entry.
Status host_forest(const std::vector<double>& work, int64_t K, tnx_traj::mst::Layout layout, std::vector<TreeEdge>* tree,
                   Diagnostics* diagnostics) {
    tnx_traj::mst::Tree found;
    const Status st =
        tnx_traj::mst::minimum_spanning_tree(work.data(), K, tnx_traj::mst::Catalog::lower, &found, layout, nullptr);
    if (st == Status::reference_error) {
        if (diagnostics) diagnostics->message = k_empty_graph_message;
        return st;
    }
    if (st != Status::ok) return st;
    tree->clear();
    for (const tnx_traj::mst::Edge& e : found.edges) tree->push_back({e.first, e.second, e.weight});
    return Status::ok;
}

// The forest that tnx_traj::mst gives for the costs of tree_cost of the K points when equal weights decide
// (its Prim's algorithm on its binary heap, grow_forest and PrimHeap of cluster_tree.cpp: a vertex that
// joins pushes its pairs with the vertices outside the tree in increasing vertex index; on a push an entry
// rises above a parent of equal weight; on a pop the last entry takes the root and goes down to the left child
// unless the right one is strictly lighter in weight, only past a strictly lighter one; the first pair that
// pops with its other vertex outside joins it; the heap is emptied when every vertex has joined), on a
// connected graph whose minimum spanning trees have the largest weight `bound`, with the costs formed as each
// vertex joins instead of a K x K matrix.
//   An entry heavier than the bound never pops before the last vertex joins: while a vertex is outside, the
// lightest pair across the cut weighs at most the bound (a minimum spanning tree crosses the cut) and waits in
// the heap since its inner end joined. So such an entry is kept only as a place: it does not move the lighter
// ones (they rise past it and the last entry sinks past it, both ways as with its own weight), and its moves
// among other heavy entries stay below the lighter ones. The forest, its weights and its order are those of
// tnx_traj::mst; false when a heavy entry would pop (the bound does not hold) or the forest does not span the
// points, and the caller forms the matrix. tree: the edges (first < second) in the order of the edge ids of the
// lower catalog, as host_forest gives. Memory, for each unordered pair: 4 bytes (reserved) and, for a pair not
// heavier than the bound, 16 (up to 48 while the vector grows), against 16 bytes of the dense matrix and 16 (up to
// 48) for an entry that the heap of tnx_traj::mst holds.
bool heap_forest(const double* C, const double* norm_c, const ProductTail& tail, int64_t K, double bound,
                 std::vector<TreeEdge>* tree) {
    // (the 32-bit vertex ids of tnx_traj::mst, as spanning_tree checks)
    if (K < 1 || K > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) return false;
    struct Light {
        double weight;
        uint32_t source, target;
    };
    // (a binary min-heap on the weight; a heavy entry holds its place with the weight +inf)
    constexpr double heavy_weight = std::numeric_limits<double>::infinity();
    std::vector<Light> light;
    std::vector<int32_t> heap;     // the entries: an index into light, or -1 for an entry heavier than the bound
    // (every unordered pair is pushed at most once, by the first of its ends to join)
    heap.reserve(static_cast<size_t>(K) * static_cast<size_t>(K - 1) / 2);
    std::vector<unsigned char> in_tree(static_cast<size_t>(K), 0);
    std::vector<TreeEdge> accepted;
    auto weight_of = [&](int32_t entry) { return entry < 0 ? heavy_weight : light[static_cast<size_t>(entry)].weight; };
    auto join = [&](int64_t v) {
        in_tree[static_cast<size_t>(v)] = 1;
        for (int64_t u = 0; u < K; ++u) {
            if (u == v || in_tree[static_cast<size_t>(u)]) continue;
            const double x = tree_cost(C, norm_c, tail, v, u);
            if (x == 0.0) continue;                                 // +0 and -0: no edge
            if (x > bound) {
                heap.push_back(-1);
                continue;
            }
            if (light.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) return false;
            light.push_back(Light{x, static_cast<uint32_t>(v), static_cast<uint32_t>(u)});
            const int32_t id = static_cast<int32_t>(light.size() - 1);
            size_t i = heap.size();
            heap.push_back(id);
            while (i > 0) {
                const size_t parent = (i - 1) / 2;
                if (weight_of(heap[parent]) < x) break;
                heap[i] = heap[parent];
                heap[parent] = id;
                i = parent;
            }
        }
        return true;
    };
    int64_t joined = 0;
    for (int64_t root = 0; root < K; ++root) {
        if (in_tree[static_cast<size_t>(root)]) continue;
        if (!join(root)) return false;
        ++joined;
        while (!heap.empty()) {
            if (joined == K) {
                heap.clear();
                break;
            }
            const int32_t top = heap.front();
            if (top < 0) return false;                              // a heavy entry would pop
            const int32_t last = heap.back();
            heap.pop_back();
            const size_t n = heap.size();
            if (n > 0) {
                heap[0] = last;
                const double moving = weight_of(last);
                size_t i = 0;
                for (;;) {
                    const size_t left = 2 * i + 1;
                    if (left >= n) break;
                    const size_t right = left + 1;
                    const size_t child = (right >= n || weight_of(heap[left]) <= weight_of(heap[right])) ? left : right;
                    if (!(weight_of(heap[child]) < moving)) break;
                    heap[i] = heap[child];
                    heap[child] = last;
                    i = child;
                }
            }
            const Light e = light[static_cast<size_t>(top)];   // (a copy, so that no reference outlives a join)
            if (in_tree[e.target]) continue;
            accepted.push_back({std::min<int64_t>(e.source, e.target), std::max<int64_t>(e.source, e.target), e.weight});
            if (!join(e.target)) return false;
            ++joined;
        }
    }
    if (static_cast<int64_t>(accepted.size()) != K - 1) return false;
    std::sort(accepted.begin(), accepted.end(), [](const TreeEdge& a, const TreeEdge& b) {
        return a.second != b.second ? a.second < b.second : a.first < b.first;
    });
    *tree = std::move(accepted);
    return true;
}

// The minimum spanning forest of SimplePPT (the cost matrix of the principal points, lower
// catalog, with the costs of the exact path: tree_cost with the tail of C^T C): on the engine when it
// is the only one; otherwise (equal weights that let another forest be minimal) the forest of the exact
// path's tnx_traj::mst, whose heap decides those ties (heap_forest, or tnx_traj::mst itself on the dense
// matrix of tree_cost); and the forest of the exact path's own cost matrix (exact_cost_matrix) for points
// whose norms come near the overflow (SimplePPT leaves such points to the exact path before its spanning
// tree: for the step check of the trees). A cost matrix without a non-zero entry (the diagonal included) is
// the reference error of the exact path. *form (nullable, left as it is for a status before any form: K
// outside the vertex ids of tnx_traj::mst, invalid_argument; twice the largest norm not finite, unsupported; an
// error of the tail, internal_error; an exception of the engine or of an allocation of the tail leaves it too):
// 1 the engine, 0 heap_forest, 3 tnx_traj::mst on the dense matrix of tree_cost, 2 the cost matrix of the exact
// path.
Status spanning_tree(Engine& engine, const tnx_traj::ppt::BlasLapack& blas, const double* C, const double* norm_c,
                     int64_t K, std::vector<TreeEdge>* tree, Diagnostics* diagnostics, int* form = nullptr) {
    // (the vertex ids of tnx_traj::mst: 32 bits, its invalid_argument beyond; the engine takes fewer points still,
    // K <= (2^31 - 1) / 64, and refuses more with an exception)
    if (K < 1 || K > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) return Status::invalid_argument;
    // The exact path rejects a non-finite cost (the diagonal included). A cost lies in
    // [0, 2 (norm_c[i] + norm_c[j])] up to rounding (|2 c_i.c_j| <= norm_c[i] + norm_c[j]): all are
    // finite when 4 times the largest norm is, and the cost of the largest point with itself is not
    // when twice the largest norm is not; between the two the exact path's cost matrix decides, its
    // checks and its forest (a cost within one rounding of the overflow as the exact path forms it).
    double largest = 0.0;
    for (int64_t j = 0; j < K; ++j) largest = std::max(largest, norm_c[j]);
    if (!std::isfinite(largest + largest)) return Status::unsupported;
    if (!std::isfinite(4.0 * largest * (1.0 + 0x1p-50))) {
        if (form) *form = 2;
        std::vector<double> costs;
        const Status st = exact_cost_matrix(blas, C, norm_c, K, &costs);
        if (st != Status::ok) return st;
        return host_forest(costs, K, tnx_traj::mst::Layout::col_major, tree, diagnostics);
    }
    ProductTail tail;
    const Status tail_status = product_tail(blas, C, K, &tail);
    if (tail_status != Status::ok) return tail_status;
    if (engine.spanning_tree(C, norm_c, K, tail, tree)) {
        if (form) *form = 1;
        if (!tree->empty()) return Status::ok;
        // no edge: every off-diagonal cost is zero; the diagonal decides
        for (int64_t j = 0; j < K; ++j)
            if (tree_cost(C, norm_c, tail, j, j) != 0.0) return Status::ok;
        if (diagnostics) diagnostics->message = k_empty_graph_message;
        return Status::reference_error;
    }
    if (form) *form = 0;
    // (the engine's forest, a minimum spanning tree when it spans the points, gives the bound of heap_forest;
    // the test switch of Engine::dense_trees runs the dense matrix instead)
    if (static_cast<int64_t>(tree->size()) == K - 1 && !engine.dense_trees()) {
        double bound = 0.0;
        for (const TreeEdge& e : *tree) bound = std::max(bound, e.weight);
        std::vector<TreeEdge> found;
        if (heap_forest(C, norm_c, tail, K, bound, &found)) {
            *tree = std::move(found);
            return Status::ok;
        }
    }
    if (form) *form = 3;
    const size_t kk = static_cast<size_t>(K) * static_cast<size_t>(K);
    std::vector<double> work(kk);
    // (tree_cost reads Phi(max, min): symmetric, so its own row-major form)
    for (int64_t j = 0; j < K; ++j)
        for (int64_t i = 0; i < K; ++i) work[i + j * K] = tree_cost(C, norm_c, tail, i, j);
    return host_forest(work, K, tnx_traj::mst::Layout::row_major, tree, diagnostics);
}

}  // namespace

// The center update of the exact path on the dense Q = 2 (diag(degree) - W) + gamma diag(col_p): the
// inverse of matrix_inverse (its rejections and messages) and C = B Q^-1 by matrix_product.
static Status exact_center_update(const tnx_traj::ppt::BlasLapack& blas, const std::vector<TreeEdge>& tree,
                           const double* col_p, int64_t K, double gamma, const double* B, double* C,
                           Diagnostics* diagnostics) {
    const size_t kk = static_cast<size_t>(K) * static_cast<size_t>(K);
    std::vector<double> indicator(kk, 0.0), degree(static_cast<size_t>(K), 0.0), q(kk), inverse(kk);
    for (const TreeEdge& t : tree) {
        indicator[t.first + t.second * K] = 1.0;
        indicator[t.second + t.first * K] = 1.0;
    }
    for (int64_t j = 0; j < K; ++j) {
        int64_t count = 0;
        for (int64_t i = 0; i < K; ++i)
            if (indicator[i + j * K] != 0.0) ++count;
        degree[j] = static_cast<double>(count);
    }
    for (int64_t j = 0; j < K; ++j)
        for (int64_t i = 0; i < K; ++i) {
            const size_t p = static_cast<size_t>(i + j * K);
            const double dg = (i == j) ? degree[i] : 0.0;
            const double dp = (i == j) ? col_p[i] : 0.0;
            const double left = 2.0 * (dg - indicator[p]);
            const double right = gamma * dp;
            q[p] = left + right;
        }
    Status st = tnx_traj::ppt::matrix_inverse(blas, q.data(), K, inverse.data(), diagnostics, 1);
    if (st != Status::ok) return st;
    return tnx_traj::ppt::matrix_product(blas, B, 2, K, inverse.data(), K, C);
}

Status solve_tree_system(const std::vector<TreeEdge>& tree, const double* col_p, int64_t K, double gamma,
                         const double* B, double* C, bool* exact_decides) {
    try {
        if (col_p == nullptr || B == nullptr || C == nullptr || exact_decides == nullptr || K < 1)
            return Status::invalid_argument;
        *exact_decides = false;
        // the rejections in the order of the exact path: a non-finite Q, a zero pivot, the condition, then a
        // non-finite B (its product with the inverse)
        if (!all_finite(col_p, static_cast<size_t>(K))) return Status::unsupported;
        TreeElimination e;
        if (!eliminate(tree, col_p, K, gamma, &e)) return Status::internal_error;
        if (!e.finite) return Status::unsupported;
        // (a zero pivot, a condition within 2^12 of the threshold of the exact path, or a non-finite B: the
        // exact path decides)
        if (e.zero_pivot >= 0) {
            *exact_decides = true;
            return Status::ok;
        }
        const double inverse_norm = inverse_norm_estimate(e);
        const double rcond = (inverse_norm > 0.0 && e.norm1 > 0.0) ? (1.0 / e.norm1) / inverse_norm : 0.0;
        if (!(rcond >= 0x1p-40) || !all_finite(B, static_cast<size_t>(2 * K))) {
            *exact_decides = true;
            return Status::ok;
        }
        // C^T = Q^-1 B^T (Q is symmetric): one solve for each coordinate.
        std::vector<double> r(static_cast<size_t>(K));
        for (int64_t a = 0; a < 2; ++a) {
            for (int64_t k = 0; k < K; ++k) r[k] = B[a + 2 * k];
            e.solve(r.data());
            for (int64_t k = 0; k < K; ++k) C[a + 2 * k] = r[k];
        }
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

Status simpleppt_device(Engine& engine, const double* X, int64_t m, const double* C0, int64_t K,
                        const tnx_traj::ppt::PptParams& params, tnx_traj::ppt::PptResult* out,
                        Diagnostics* diagnostics, std::vector<TreeEdge>* tree_edges, bool* exact_decides,
                        int64_t decide_at, const tnx_traj::ppt::BlasLapack& blas, ExactReason* reason) {
    if (exact_decides == nullptr) return Status::invalid_argument;
    *exact_decides = false;
    if (reason) *reason = ExactReason::none;
    auto leave = [&](ExactReason why) {
        *exact_decides = true;
        if (reason) *reason = why;
        return Status::ok;
    };
    using tnx_traj::ppt::colmajor_col_sums_squared;
    using tnx_traj::ppt::extended_sum_all;
    if (out == nullptr || X == nullptr || C0 == nullptr) return Status::invalid_argument;
    if (m < 1 || K < 1) return Status::invalid_argument;
    if (params.maxiter < 1) return Status::unsupported;
    const size_t dk = static_cast<size_t>(2 * K), kk = static_cast<size_t>(K) * static_cast<size_t>(K);
    if (!all_finite(X, static_cast<size_t>(2 * m)) || !all_finite(C0, dk)) return Status::unsupported;
    if (!std::isfinite(params.gamma) || !std::isfinite(params.sigma) || !std::isfinite(params.eps))
        return Status::unsupported;
    const double gamma = params.gamma, sigma = params.sigma;
    std::vector<double> norm_x(static_cast<size_t>(m));
    colmajor_col_sums_squared(X, 2, m, norm_x.data());
    if (!all_finite(norm_x.data(), norm_x.size())) return Status::unsupported;
    // (a sigma that the soft assignment of the engine does not take, and a gamma for which the center update along
    // the tree and the bound of the points below do not hold, which the exact path computes with)
    if (!(sigma > 0.0) || !(gamma > 0.0)) return leave(ExactReason::parameters);
    const double largest_norm_x = *std::max_element(norm_x.begin(), norm_x.end());
    // Norms near the overflow: the exact path decides, with its checks of every distance and its values. From
    // the second iteration on the points of both paths are convex combinations of the cells (Q is a nonsingular
    // M-matrix with Q 1 = gamma col_p, so gamma P Q^-1 has nonnegative columns that sum to 1), up to the
    // roundings of a center update that the condition bound of solve_tree_system (2^-40) keeps within 2^-12
    // relative; so eight times the largest squared norm of the cells bounds their costs and distances (gamma > 0,
    // checked above; the points are checked again in every iteration).
    if (near_overflow(largest_norm_x, 0.0, 2.0)) return leave(ExactReason::cells);
    engine.soft_cells(X, norm_x.data(), m);
    // (the device memory of the soft assignments is released on every way out)
    struct EndSoft {
        Engine& engine;
        ~EndSoft() { engine.end_soft(); }
    } end_soft{engine};

    std::vector<double> C(C0, C0 + dk), norm_c(static_cast<size_t>(K));
    std::vector<double> nonzero, objectives, B(dk), next(dk);
    std::vector<TreeEdge> tree;
    std::vector<std::vector<std::pair<int64_t, double>>> incident(static_cast<size_t>(K));
    SoftSums sums;
    // Points whose norms are not finite or come near the overflow: the exact path decides. On the first iteration
    // they are C0, the points of the exact path; from the second on they come from the center update of the CUDA
    // path (convex combinations of the cells, as those of the exact path: the bound with the factor 2 of the
    // check of the cells above).
    auto points_leave = [&](bool own) {
        colmajor_col_sums_squared(C.data(), 2, K, norm_c.data());
        return !all_finite(norm_c.data(), norm_c.size()) ||
               near_overflow(largest_norm_x, *std::max_element(norm_c.begin(), norm_c.end()), own ? 2.0 : 1.0);
    };
    // A status of the steps below on quantities of the CUDA path (the trees of its own points, its soft assignment,
    // its center update): the exact path decides, except for errors of the engine or of the arguments. On the
    // first iteration the tree step reads C0, so its status and message are those of the exact path.
    auto own_status = [&](Status st) {
        return st == Status::internal_error || st == Status::invalid_argument ? st : leave(ExactReason::device_status);
    };
    bool converged = false;
    for (int64_t iter = 1; iter <= params.maxiter; ++iter) {
        if (points_leave(iter > 1)) return leave(ExactReason::points);
        TNX_M3_STAGE("ppt.host");
        Diagnostics tree_diagnostics;
        Status st = spanning_tree(engine, blas, C.data(), norm_c.data(), K, &tree, &tree_diagnostics);
        TNX_M3_STAGE("ppt.tree");
        if (st != Status::ok) {
            if (iter > 1) return own_status(st);
            // (the tree step leaves a message only; the exact path's tree takes no diagnostics)
            if (diagnostics && !tree_diagnostics.message.empty()) diagnostics->message = tree_diagnostics.message;
            return st;
        }
        // obj_W: the sum of the entries of the symmetric tree weight matrix in column-major order
        // (column j: the weights of the edges at j by increasing other end).
        for (auto& list : incident) list.clear();
        for (const TreeEdge& e : tree) {
            incident[e.first].emplace_back(e.second, e.weight);
            incident[e.second].emplace_back(e.first, e.weight);
        }
        nonzero.clear();
        for (auto& list : incident) {
            std::sort(list.begin(), list.end());
            for (const auto& entry : list) nonzero.push_back(entry.second);
        }
        const double obj_w = extended_sum_all(nonzero.data(), static_cast<int64_t>(nonzero.size()));
        TNX_M3_STAGE("ppt.host");
        engine.soft_assign(C.data(), norm_c.data(), K, sigma, &sums);
        TNX_M3_STAGE("ppt.soft");
        // (every distance is finite below the overflow bound: a flag of the kernel is an error of the engine)
        if (!sums.finite_distance) return Status::internal_error;
        const double obj_p = (-sigma) * sums.log_total;
        const double obj = obj_w + (gamma * obj_p);
        objectives.push_back(obj);
        if (iter > 1) {
            const double previous = objectives[static_cast<size_t>(iter - 2)];
            const double relative_diff = std::fabs(previous - obj) / std::fabs(previous);
            if (relative_diff < params.eps) {
                converged = true;
                break;
            }
        }
        if (K == 1) {
            if (diagnostics) diagnostics->message = k_single_point_message;
            return Status::reference_error;
        }
        if (!sums.finite_p) return own_status(Status::unsupported);
        for (size_t p = 0; p < dk; ++p) B[p] = gamma * sums.xp[p];
        st = solve_tree_system(tree, sums.col_p.data(), K, gamma, B.data(), next.data(), exact_decides);
        TNX_M3_STAGE("ppt.solve");
        if (st != Status::ok) return own_status(st);
        if (*exact_decides) return leave(ExactReason::center_update);
        if (iter == decide_at) return leave(ExactReason::test_switch);
        C.swap(next);
    }
    // (the points of the last center update, when the iterations ran out)
    if (!converged && points_leave(true)) return leave(ExactReason::points);
    out->centers = C;
    out->tree_weights.assign(kk, 0.0);
    for (const TreeEdge& e : tree) {
        out->tree_weights[e.first + e.second * K] = 1.0;
        out->tree_weights[e.second + e.first * K] = 1.0;
    }
    out->assignment.clear();
    out->objectives = objectives;
    if (tree_edges) *tree_edges = tree;
    return Status::ok;
}

namespace {

// The candidate tip connections of connect_tips (select_tip_connections on the Holm-adjusted
// q matrix of compute_partition_stats) without the km x km matrices: a q below qval <= 0.5 needs
// a p below qval, and the pairs without links have p >= 0.5 (an upper normal tail at -theta <= 0)
// except those of a module without links (theta = 0 and variance 0, p = 0); the Holm ranks of
// these candidates among all km^2 values are their ranks among themselves. So the pairs and the
// zero flag equal those of the exact path. Returns unsupported when this form does not apply
// (qval > 0.5 or no link at all: the caller then runs the exact form).
Status sparse_tip_connections(int64_t vertex_count, const std::vector<std::pair<int32_t, int32_t>>& edges,
                              const std::vector<int32_t>& membership, const std::vector<char>& tip, double qval,
                              TipConnections* out, Diagnostics* diagnostics) {
    using tnx_traj::ppt::normal_upper_tail;
    if (!(qval <= 0.5)) return Status::unsupported;
    std::vector<int32_t> levels(membership);
    std::sort(levels.begin(), levels.end());
    levels.erase(std::unique(levels.begin(), levels.end()), levels.end());
    const int64_t K = static_cast<int64_t>(levels.size());
    if (K < 2) return Status::unsupported;
    std::vector<int64_t> module_of(static_cast<size_t>(vertex_count));
    for (int64_t v = 0; v < vertex_count; ++v)
        module_of[v] = std::lower_bound(levels.begin(), levels.end(), membership[v]) - levels.begin();
    // the links of each module: the other module of each edge end, counted
    std::vector<int64_t> start(static_cast<size_t>(K) + 1, 0);
    for (const auto& e : edges) {
        if (e.first < 1 || e.second < 1 || e.first > vertex_count || e.second > vertex_count)
            return Status::invalid_argument;
        const int64_t a = module_of[e.first - 1], b = module_of[e.second - 1];
        if (a == b) continue;
        ++start[a + 1];
        ++start[b + 1];
    }
    for (int64_t i = 0; i < K; ++i) start[i + 1] += start[i];
    std::vector<int64_t> other(static_cast<size_t>(start[K])), fill(start.begin(), start.end() - 1);
    for (const auto& e : edges) {
        const int64_t a = module_of[e.first - 1], b = module_of[e.second - 1];
        if (a == b) continue;
        other[fill[a]++] = b;
        other[fill[b]++] = a;
    }
    // per module: the linked modules with their counts (increasing module)
    std::vector<std::vector<std::pair<int64_t, double>>> links(static_cast<size_t>(K));
    std::vector<double> row(static_cast<size_t>(K), 0.0);
    double total = 0.0;
    for (int64_t i = 0; i < K; ++i) {
        std::sort(other.begin() + start[i], other.begin() + start[i + 1]);
        for (int64_t t = start[i]; t < start[i + 1];) {
            int64_t u = t;
            while (u < start[i + 1] && other[u] == other[t]) ++u;
            links[i].emplace_back(other[t], static_cast<double>(u - t));
            t = u;
        }
        row[i] = static_cast<double>(start[i + 1] - start[i]);   // integer counts: exact
        total += row[i];
    }
    if (!(total > 0.0)) return Status::unsupported;
    std::vector<double> share(static_cast<size_t>(K));
    for (int64_t i = 0; i < K; ++i) share[i] = row[i] / total;
    struct Candidate {
        double p;
        int64_t position;   // i + j K
    };
    std::vector<Candidate> candidates;
    auto consider = [&](int64_t i, int64_t j, double count) {
        const double theta = share[i] * share[j];
        const double variance = (theta * (1.0 - theta)) / total;
        const double deviation = (count / total) - theta;
        double p = normal_upper_tail(deviation, std::sqrt(variance));
        if (std::isnan(p)) p = 0.0;
        if (p < qval || p == 0.0) candidates.push_back({p, i + j * K});
    };
    // the linked pairs (i, j) for every column j
    for (int64_t j = 0; j < K; ++j)
        for (const auto& link : links[j]) consider(link.first, j, link.second);
    // the pairs of a module without links (the diagonal included), without links themselves
    std::vector<int64_t> lonely;
    for (int64_t i = 0; i < K; ++i)
        if (share[i] == 0.0) lonely.push_back(i);
    if (!lonely.empty()) {
        std::vector<char> is_lonely(static_cast<size_t>(K), 0);
        for (int64_t i : lonely) is_lonely[i] = 1;
        for (int64_t j = 0; j < K; ++j) {
            if (is_lonely[j]) {
                for (int64_t i = 0; i < K; ++i) consider(i, j, 0.0);
            } else {
                for (int64_t i : lonely) consider(i, j, 0.0);
            }
        }
    }
    // Holm: increasing p, equal values in position order; q = min(1, running maximum of
    // (family - rank) p), family = K^2
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.p < b.p || (a.p == b.p && a.position < b.position);
    });
    const double family = static_cast<double>(K) * static_cast<double>(K);
    double running = 0.0;
    std::vector<int64_t> selected;
    out->any_zero = false;
    out->pairs.clear();
    for (size_t rank = 0; rank < candidates.size(); ++rank) {
        const double scaled = (family - static_cast<double>(rank)) * candidates[rank].p;
        running = rank == 0 ? scaled : (running > scaled ? running : scaled);
        const double q = running > 1.0 ? 1.0 : running;
        if (q == 0.0) out->any_zero = true;
        if (q < qval) selected.push_back(candidates[rank].position);
    }
    std::sort(selected.begin(), selected.end());   // column-major order
    const int64_t points = static_cast<int64_t>(tip.size());
    for (int64_t position : selected) {
        const int64_t i = position % K, j = position / K;
        if (i < points && tip[i] && j < points && tip[j]) out->pairs.emplace_back(i, j);
    }
    (void)diagnostics;
    return Status::ok;
}

// Breadth-first distances from s in a graph given by adjacency lists (-1: not reached).
std::vector<int64_t> bfs(const std::vector<std::vector<int64_t>>& adj, int64_t s) {
    std::vector<int64_t> d(adj.size(), -1);
    std::vector<int64_t> q{s};
    d[s] = 0;
    for (size_t h = 0; h < q.size(); ++h)
        for (int64_t w : adj[q[h]])
            if (d[w] < 0) {
                d[w] = d[q[h]] + 1;
                q.push_back(w);
            }
    return d;
}

// The largest breadth-first distance in a forest (two searches per tree).
int64_t forest_diameter(const std::vector<std::vector<int64_t>>& adj) {
    const int64_t K = static_cast<int64_t>(adj.size());
    std::vector<char> seen(static_cast<size_t>(K), 0);
    int64_t best = 0;
    for (int64_t s0 = 0; s0 < K; ++s0) {
        if (seen[s0]) continue;
        const std::vector<int64_t> d0 = bfs(adj, s0);
        int64_t far = s0;
        for (int64_t v = 0; v < K; ++v)
            if (d0[v] >= 0) {
                seen[v] = 1;
                if (d0[v] > d0[far]) far = v;
            }
        const std::vector<int64_t> d1 = bfs(adj, far);
        for (int64_t v = 0; v < K; ++v) best = std::max(best, d1[v]);
    }
    return best;
}

// connect_tips_with_graph of the exact path for the spanning tree W of SimplePPT (a forest:
// the diameter takes two breadth-first searches per tree), with the tip connections of
// sparse_tip_connections and the largest edge of the Euclidean spanning forest of the points on
// the engine; loop_edges gets the edges of the loop-closed graph with their counts (an added
// edge found twice counts twice), as the dense loop tree of the exact path.
Status connect_tips_device(Engine& engine, const double* C, const std::vector<TreeEdge>& tree, int64_t K,
                           const std::vector<int32_t>& kmeans_cluster,
                           const std::vector<std::pair<int32_t, int32_t>>& connection_edges, int64_t m,
                           const ExactSettings& s, std::vector<double>* loop_tree, Diagnostics* diagnostics) {
    if (C == nullptr || loop_tree == nullptr || K < 1 || m < 1) return Status::invalid_argument;
    if (static_cast<int64_t>(kmeans_cluster.size()) != m) return Status::invalid_argument;
    std::vector<std::vector<int64_t>> adj(static_cast<size_t>(K));
    for (const TreeEdge& e : tree) {
        adj[e.first].push_back(e.second);
        adj[e.second].push_back(e.first);
    }
    for (auto& a : adj) std::sort(a.begin(), a.end());
    std::vector<char> tip(static_cast<size_t>(K), 0);
    for (int64_t v = 0; v < K; ++v) tip[v] = adj[v].size() == 1;
    // The checks of the exact form: the modules and their consecutive labels.
    {
        std::vector<int32_t> lv(kmeans_cluster);
        std::sort(lv.begin(), lv.end());
        lv.erase(std::unique(lv.begin(), lv.end()), lv.end());
        if (lv.size() == 1) {
            // a single module: the reference error of compute_partition_stats (without its message, as
            // the exact path calls it)
            tnx_traj::ppt::PartitionStats stats;
            return tnx_traj::ppt::compute_partition_stats(m, connection_edges, kmeans_cluster, s.partition_qval,
                                                          &stats, nullptr, 1);
        }
        for (size_t i = 0; i < lv.size(); ++i)
            if (lv[i] != static_cast<int32_t>(i + 1))
                return unsupported(diagnostics, "connect_tips: the k-means labels of the partition "
                                                "are not consecutive from 1");
    }
    TipConnections tc;
    Status st = sparse_tip_connections(m, connection_edges, kmeans_cluster, tip, s.partition_qval, &tc, diagnostics);
    if (st == Status::unsupported) {
        tnx_traj::ppt::PartitionStats stats;
        st = tnx_traj::ppt::compute_partition_stats(m, connection_edges, kmeans_cluster, s.partition_qval, &stats,
                                                    nullptr, 1);
        if (st != Status::ok) return st;
        tc = select_tip_connections(stats.q, stats.modules, tip, s.partition_qval);
    } else if (st != Status::ok) {
        return st;
    }
    loop_tree->assign(static_cast<size_t>(K) * static_cast<size_t>(K), 0.0);
    for (int64_t i = 0; i < K; ++i)
        for (int64_t j : adj[i]) (*loop_tree)[i + j * K] = 1.0;
    if (!tc.any_zero || tc.pairs.empty()) return Status::ok;
    if (tc.pairs.size() == 1) {
        if (diagnostics)
            diagnostics->message = "close_loop: exactly one pair of tips qualifies for a loop "
                                   "edge, a case Monocle 3 stops on. Rerun with "
                                   "close_loop=False";
        return Status::reference_error;
    }
    const int64_t diameter = forest_diameter(adj);
    const double max_node_dist = engine.largest_tree_edge(C, K);
    const double geo_limit = s.geodesic_distance_ratio * static_cast<double>(diameter);
    const double euc_limit = s.euclidean_distance_ratio * max_node_dist;
    std::vector<std::vector<int64_t>> dist_cache(static_cast<size_t>(K));
    for (const auto& pr : tc.pairs) {
        const int64_t a = pr.first, b = pr.second;
        if (dist_cache[a].empty()) dist_cache[a] = bfs(adj, a);
        const int64_t g = dist_cache[a][b];
        const double gd = g < 0 ? std::numeric_limits<double>::infinity() : static_cast<double>(g);
        double e2 = 0.0;
        for (int t = 0; t < 2; ++t) {
            const double diff = C[a * 2 + t] - C[b * 2 + t];
            e2 += diff * diff;
        }
        const double ed = std::sqrt(e2);
        if (gd >= geo_limit && euc_limit > ed) {
            if (a == b) return unsupported(diagnostics, "connect_tips: a loop edge would join a tip to itself");
            (*loop_tree)[a + b * K] += 1.0;
            (*loop_tree)[b + a * K] += 1.0;
        }
    }
    return Status::ok;
}

// Sum of two terms (binary80 accumulation from +0, one rounding), as the exact path.
double extended_sum_of_two(double x, double y) {
    const double v[2] = {x, y};
    return tnx_traj::curve::extended_sum(v, 2, 1, false);
}

double euclidean2(const double* a, const double* b) {
    double s = 0.0;
    for (int t = 0; t < 2; ++t) {
        const double u = a[t] - b[t];
        s += u * u;
    }
    return std::sqrt(s);
}

// project_graph_and_order of the exact path (findNearestPointOnMST, project2MST, the projected
// cell graph, order_cells) with the nearest principal points from the engine and integer keys in
// place of the names while the graph is built: the rows are ordered by the rank of their group
// name (the same order as the names, compared byte by byte), and the vertices of the projected
// graph are numbered by first appearance of their entity (a cell or a principal point), which
// stands for its name (the names are distinct). The outputs equal those of the exact form.
Status project_graph_and_order_device(Engine& engine, const double* Y, const NamedGraph& pg, const double* embedding,
                                      int64_t cells, const std::vector<int32_t>& partitions,
                                      const std::vector<int64_t>& roots, const std::vector<std::string>& names,
                                      bool given_names, ExactResult* out, Diagnostics* diagnostics) {
    const int64_t K = static_cast<int64_t>(pg.vertex_names.size());
    if (Y == nullptr || embedding == nullptr || out == nullptr) return Status::invalid_argument;
    if (K < 1 || cells < 1 || static_cast<int64_t>(partitions.size()) != cells ||
        static_cast<int64_t>(names.size()) != cells)
        return Status::invalid_argument;
    const int64_t d = 2;
    if (given_names) {
        // Cell names must not coincide with principal-point names (the default names "c<i>" never do).
        std::unordered_map<std::string, int64_t> pn;
        for (int64_t k = 0; k < K; ++k) pn.emplace(pg.vertex_names[k], k);
        for (const auto& nm : names)
            if (pn.count(nm))
                return unsupported(diagnostics, "the cell name '" + nm + "' equals the name of a principal point");
    }
    out->principal_points.assign(Y, Y + d * K);
    out->principal_point_names = pg.vertex_names;
    out->principal_graph_vertices = pg.vertex_names;
    out->principal_graph_edges.clear();
    for (const auto& e : pg.edges)
        out->principal_graph_edges.emplace_back(pg.vertex_names[e.first], pg.vertex_names[e.second]);

    const std::vector<NamedGraph> comps = decompose(pg);
    int64_t ncomp = 0;
    const std::vector<int64_t> comp_of = component_membership(pg, &ncomp);
    std::vector<std::vector<int64_t>> comp_vertices(static_cast<size_t>(ncomp));
    for (int64_t v = 0; v < K; ++v) comp_vertices[comp_of[v]].push_back(v);
    std::vector<int32_t> labels(partitions);
    std::sort(labels.begin(), labels.end());
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
    const int64_t nlab = static_cast<int64_t>(labels.size());
    const double* zx = embedding;
    const double* zy = embedding + cells;

    // findNearestPointOnMST: every principal point when the component and partition counts
    // differ; otherwise component c for the cells of partition c + 1, the local index shifted by
    // the vertex counts of the earlier components.
    std::vector<int64_t> closest(static_cast<size_t>(cells), -1);
    std::vector<int64_t> place;
    if (nlab != ncomp) {
        std::vector<std::vector<int64_t>> all(1, std::vector<int64_t>(static_cast<size_t>(K)));
        std::iota(all[0].begin(), all[0].end(), 0);
        engine.nearest_points(embedding, cells, Y, all, nullptr, &place);
        closest = place;
    } else {
        for (int64_t c = 0; c < ncomp; ++c)
            if (labels[c] != c + 1)
                return unsupported(diagnostics, "partition codes must be the consecutive integers "
                                                "1 to the number of partitions");
        std::vector<int64_t> offset(static_cast<size_t>(ncomp), 0);
        for (int64_t c = 1; c < ncomp; ++c) offset[c] = offset[c - 1] + static_cast<int64_t>(comp_vertices[c - 1].size());
        std::vector<int64_t> group(static_cast<size_t>(cells));
        for (int64_t i = 0; i < cells; ++i) group[i] = partitions[i] - 1;
        engine.nearest_points(embedding, cells, Y, comp_vertices, &group, &place);
        for (int64_t i = 0; i < cells; ++i) closest[i] = offset[group[i]] + place[i];
    }
    // project2MST: projection on the incident edges of the nearest principal point.
    std::vector<std::vector<int64_t>> adj(static_cast<size_t>(K));
    for (const auto& e : pg.edges) {
        adj[e.first].push_back(e.second);
        adj[e.second].push_back(e.first);
    }
    for (auto& a : adj) {
        std::sort(a.begin(), a.end());
        a.erase(std::unique(a.begin(), a.end()), a.end());
    }
    std::vector<double> P(static_cast<size_t>(d * cells));
    std::vector<int64_t> other(static_cast<size_t>(cells));
    for (int64_t i = 0; i < cells; ++i) {
        const double z[2] = {zx[i], zy[i]};
        const int64_t c = closest[i];
        if (c < 0 || c >= K) return Status::internal_error;
        if (adj[c].empty())
            return unsupported(diagnostics, "a principal point without edges is the nearest point "
                                            "of a cell, which cannot be projected");
        const double* A = Y + c * d;
        double best = std::numeric_limits<double>::infinity();
        int64_t arg = -1;
        double bq[2] = {0.0, 0.0};
        for (int64_t nb : adj[c]) {
            const double* B = Y + nb * d;
            const double ab0 = B[0] - A[0], ab1 = B[1] - A[1];
            const double ab2 = extended_sum_of_two(ab0 * ab0, ab1 * ab1);
            double q[2];
            if (ab2 == 0.0) {
                q[0] = A[0];
                q[1] = A[1];
            } else {
                const double ap0 = z[0] - A[0], ap1 = z[1] - A[1];
                const double t = extended_sum_of_two(ap0 * ab0, ap1 * ab1) / ab2;
                if (t < 0.0) {
                    q[0] = A[0];
                    q[1] = A[1];
                } else if (t > 1.0) {
                    q[0] = B[0];
                    q[1] = B[1];
                } else {
                    q[0] = A[0] + t * ab0;
                    q[1] = A[1] + t * ab1;
                }
            }
            if (std::isnan(q[0]) || std::isnan(q[1])) {
                q[0] = B[0];
                q[1] = B[1];
            }
            const double dd = euclidean2(z, q);
            if (arg < 0 || dd < best) {
                best = dd;
                arg = nb;
                bq[0] = q[0];
                bq[1] = q[1];
            }
        }
        P[i * d] = bq[0];
        P[i * d + 1] = bq[1];
        other[i] = arg;
    }
    // The partition loop of project2MST; the projected cell graph by entity: cell i -> i,
    // principal point k -> cells + k.
    std::vector<int32_t> plab(partitions);
    if (ncomp == 1 && nlab > 1) std::fill(plab.begin(), plab.end(), 1);
    std::vector<int32_t> loop_labels(plab);
    std::sort(loop_labels.begin(), loop_labels.end());
    loop_labels.erase(std::unique(loop_labels.begin(), loop_labels.end()), loop_labels.end());
    std::vector<int64_t> from, to;
    std::vector<double> w;
    from.reserve(static_cast<size_t>(cells + pg.edges.size()));
    to.reserve(from.capacity());
    w.reserve(from.capacity());
    // the group of a cell: (source, target) ordered by name; its rank among the group names
    std::unordered_map<int64_t, int64_t> group_rank;
    for (int32_t L : loop_labels) {
        if (L < 1 || L > ncomp)
            return unsupported(diagnostics, "partition code " + std::to_string(L) +
                                            " exceeds the number of principal graph components");
        struct Row {
            int64_t cell, source, target, group;
            double dist;
        };
        std::vector<Row> rows;
        std::vector<int64_t> keys;
        for (int64_t i = 0; i < cells; ++i) {
            if (plab[i] != L) continue;
            int64_t sa = closest[i], sb = other[i];
            if (pg.vertex_names[sb] < pg.vertex_names[sa]) std::swap(sa, sb);
            const double dx = P[i * d] - Y[sa * d], dy = P[i * d + 1] - Y[sa * d + 1];
            rows.push_back(Row{i, sa, sb, sa * K + sb, std::sqrt(extended_sum_of_two(dx * dx, dy * dy))});
            keys.push_back(sa * K + sb);
        }
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        std::vector<std::pair<std::string, int64_t>> group_names;
        group_names.reserve(keys.size());
        for (int64_t key : keys)
            group_names.emplace_back(pg.vertex_names[key / K] + "_" + pg.vertex_names[key % K], key);
        std::sort(group_names.begin(), group_names.end());
        group_rank.clear();
        for (size_t r = 0; r < group_names.size(); ++r) group_rank[group_names[r].second] = static_cast<int64_t>(r);
        for (Row& row : rows) row.group = group_rank[row.group];
        std::vector<size_t> ord(rows.size());
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](size_t x, size_t y) {
            if (rows[x].group != rows[y].group) return rows[x].group < rows[y].group;
            return rows[x].dist < rows[y].dist;
        });
        const size_t first_row = w.size();
        double minpos = std::numeric_limits<double>::infinity();
        for (size_t r = 0; r < ord.size(); ++r) {
            const Row& row = rows[ord[r]];
            const bool first = r == 0 || rows[ord[r - 1]].group != row.group;
            double a[2], b[2];
            if (first) {
                a[0] = Y[row.source * d];
                a[1] = Y[row.source * d + 1];
                from.push_back(cells + row.source);
            } else {
                const int64_t prev = rows[ord[r - 1]].cell;
                a[0] = P[prev * d];
                a[1] = P[prev * d + 1];
                from.push_back(prev);
            }
            b[0] = P[row.cell * d];
            b[1] = P[row.cell * d + 1];
            to.push_back(row.cell);
            const double sdiff = extended_sum_of_two(a[0] - b[0], a[1] - b[1]);
            const double wt = std::sqrt(sdiff * sdiff);
            if (wt > 0.0 && wt < minpos) minpos = wt;
            w.push_back(wt);
        }
        if (minpos == std::numeric_limits<double>::infinity() && diagnostics)
            diagnostics->warnings.push_back(
                "projected cell graph: no edge of this component has a positive length, so "
                "the length offset and every edge weight of the component are +Inf");
        for (size_t r = first_row; r < w.size(); ++r) w[r] = w[r] + minpos;
        const NamedGraph& cg = comps[L - 1];
        const std::vector<int64_t>& cv = comp_vertices[L - 1];
        for (const auto& e : cg.edges) {
            const int64_t ga = cv[e.first], gb = cv[e.second];
            from.push_back(cells + ga);
            to.push_back(cells + gb);
            w.push_back(euclidean2(Y + ga * d, Y + gb * d));
        }
    }
    // graph_from_edge_rows by entity: ids by first appearance in from, then in to
    std::vector<int64_t> vid(static_cast<size_t>(cells + K), -1);
    NamedGraph& g = out->projected_graph;
    g = NamedGraph();
    auto intern = [&](int64_t entity) {
        if (vid[entity] < 0) {
            vid[entity] = static_cast<int64_t>(g.vertex_names.size());
            g.vertex_names.push_back(entity < cells ? names[entity] : pg.vertex_names[entity - cells]);
        }
        return vid[entity];
    };
    for (int64_t e : from) intern(e);
    for (int64_t e : to) intern(e);
    g.edges.reserve(from.size());
    for (size_t r = 0; r < from.size(); ++r) {
        const int64_t a = vid[from[r]], b = vid[to[r]];
        g.edges.emplace_back(std::min(a, b), std::max(a, b));
    }
    g.weights = std::move(w);
    out->closest_vertex.resize(static_cast<size_t>(cells));
    for (int64_t i = 0; i < cells; ++i) out->closest_vertex[i] = static_cast<int32_t>(closest[i] + 1);
    out->projection = P;

    // order_cells / extract_general_graph_ordering.
    if (K >= 10000) {
        if (diagnostics)
            diagnostics->message = "principal graph is too large. order_cells doesn't support "
                                   "more than 10 thousand centroids.";
        return Status::reference_error;
    }
    if (roots.empty()) return Status::invalid_argument;
    out->root_pr_nodes.clear();
    std::vector<int64_t> root_nodes;
    for (int64_t r : roots) {
        if (r < 0 || r >= cells) return Status::invalid_argument;
        const int64_t k = closest[r];
        if (std::find(root_nodes.begin(), root_nodes.end(), k) == root_nodes.end()) {
            root_nodes.push_back(k);
            out->root_pr_nodes.push_back(y_name(k));
        }
    }
    std::vector<int64_t> sources;
    for (int64_t k : root_nodes) {
        double best = std::numeric_limits<double>::infinity();
        int64_t arg = -1;
        for (int64_t i = 0; i < cells; ++i) {
            const double z[2] = {zx[i], zy[i]};
            const double dd = euclidean2(Y + k * d, z);
            if (arg < 0 || dd < best) {
                best = dd;
                arg = i;
            }
        }
        if (vid[arg] < 0) return Status::internal_error;
        sources.push_back(vid[arg]);
    }
    const int64_t V = static_cast<int64_t>(g.vertex_names.size());
    std::vector<double> dist(static_cast<size_t>(sources.size() * V));
    Status st = distances(g, sources, dist.data());
    if (st != Status::ok) return st;
    out->pseudotime.assign(static_cast<size_t>(cells), std::numeric_limits<double>::infinity());
    for (int64_t i = 0; i < cells; ++i) {
        if (vid[i] < 0) return Status::internal_error;
        double best = std::numeric_limits<double>::infinity();
        for (size_t r = 0; r < sources.size(); ++r) best = std::min(best, dist[r * V + vid[i]]);
        out->pseudotime[i] = best;
    }
    return Status::ok;
}

// The initial k-means assignment on the engine. The k-means returns a status and turns an exception
// into an internal error, so an exception of the engine (a refusal for memory, a CUDA error) is kept
// here and thrown again after the k-means returns; the k-means meanwhile gets valid indices.
struct EngineAssignment {
    Engine* engine = nullptr;
    std::exception_ptr error;
};

// The diagnostics of a step that ran apart, added to `diagnostics` (its warnings after theirs, and its
// message when it set one); false when the step failed.
bool merge_diagnostics(const Diagnostics& step, Status status, Diagnostics* diagnostics) {
    if (diagnostics) {
        diagnostics->warnings.insert(diagnostics->warnings.end(), step.warnings.begin(), step.warnings.end());
        if (!step.message.empty()) diagnostics->message = step.message;
    }
    return status == Status::ok;
}

// Whether every value of x is at most bound in magnitude.
bool coordinates_below(const std::vector<double>& x, double bound) {
    for (const double v : x)
        if (!(std::fabs(v) <= bound)) return false;
    return true;
}

// Whether the engine searches the cells of X (2 x m) for their nearest cells: every binary32
// coordinate finite and at most 2^62 in magnitude, so that the margins and squared distances of
// the search are finite (no NaN in their order); the exact path's search on the host otherwise.
bool device_searchable(const double* X, int64_t m) {
    for (int64_t t = 0; t < 2 * m; ++t) {
        const float v = to_binary32(X[t]);
        if (!(std::fabs(v) <= 0x1p62f)) return false;
    }
    return true;
}

void assign_on_engine(void* context, const double* x, int64_t m, const double* c, int64_t k, int64_t* own,
                      int64_t* second) {
    auto* assignment = static_cast<EngineAssignment*>(context);
    if (!assignment->error) {
        try {
            assignment->engine->nearest_two(x, m, c, k, own, second);
            return;
        } catch (...) {
            assignment->error = std::current_exception();
        }
    }
    for (int64_t i = 0; i < m; ++i) {
        own[i] = 0;
        second[i] = k > 1 ? 1 : 0;
    }
}

}  // namespace

Status run_device(Engine& engine, const double* embedding, int64_t cells,
                  const std::vector<int32_t>& clusters, const std::vector<int32_t>& partitions,
                  const std::vector<int64_t>& roots, tnx_traj::reference_rng::RngState* state,
                  const DeviceSettings& device_settings, ExactResult* out, Diagnostics* diagnostics,
                  const std::vector<std::string>* cell_names) {
    TNX_M3_STAGE(nullptr);
    const ExactSettings& settings = device_settings.exact;
    // (the BLAS of the exact path with the pieces of its level-3 driver: the device path forms the tail of
    // C^T C with them)
    if (state == nullptr || out == nullptr || embedding == nullptr || device_settings.blas == nullptr ||
        device_settings.blas->dgemm_nn_part == nullptr || device_settings.blas->dgemm_nn_takes_driver == nullptr ||
        device_settings.blas->dgemm_nn_chain_rows == nullptr)
        return Status::invalid_argument;
    const LouvainAdvanceFn louvain = default_louvain_advance();
    ScopeInput scope;
    scope.cells = cells;
    scope.embedding = embedding;
    scope.clusters = &clusters;
    scope.partitions = &partitions;
    scope.cell_names = cell_names;
    scope.use_partition = settings.use_partition;
    scope.close_loop = settings.close_loop;
    scope.louvain_available = louvain != nullptr;
    scope.ncenter = settings.ncenter;
    scope.maxiter = settings.maxiter;
    Status st = check_scope(scope, diagnostics);
    if (st != Status::ok) return st;
    *out = ExactResult();
    const int64_t d = 2;
    std::vector<std::string> names;
    if (cell_names) {
        names = *cell_names;
    } else {
        names.reserve(static_cast<size_t>(cells));
        for (int64_t i = 0; i < cells; ++i) names.push_back(cell_name(i));
    }
    const std::vector<int32_t> plist = settings.use_partition ? partitions
                                                              : std::vector<int32_t>(static_cast<size_t>(cells), 1);
    std::vector<int32_t> labels(plist);
    std::sort(labels.begin(), labels.end());
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
    const int64_t search_k = 2 * static_cast<int64_t>(kNTrees) * kMonocleNnK;

    // The neighbors of each partition: one search for the density kNN and the connection graph of a
    // partition (the first neighbors of a search for more are those of a search for fewer), on the Annoy
    // index of the exact path (the same trees, annoy_build.h), on the engine for the partitions that
    // device_searchable accepts (the device search keeps the order of finite margins and distances) and
    // with the host search of the exact path on the library index for the others. The indices are built
    // on host threads, each from its own seed (the largest partition first, then the others in the order
    // of the partitions), while the calling thread runs the partitions in order: the k-means of a
    // partition while its index may still be built (the k-means does not use the neighbors, as on the
    // exact path), then the search of its index, which the calling thread builds itself when no thread
    // has taken it. The indices of the partitions are searched in one search when the loop reaches the
    // first of them (one search of many queries costs less than several of fewer), but for the largest
    // partition when it is not the first and has at least kAlone cells: its index is searched alone when the
    // loop reaches it, so that the partitions before it run while it is built. A partition that
    // cannot be searched returns its status, and the error of its search, when the loop reaches it, after
    // the partitions before it. With exact_search the partitions that device_searchable accepts
    // get the exact nearest cells of the engine instead (no index).
    const bool exact_search = device_settings.exact_search;
    struct PartitionInput {
        std::vector<int64_t> members;
        std::vector<double> X;
        int64_t k = 0, k_search = 0;
        bool shared_connect = false, finite_rows = true;   // finite_rows: device_searchable
        Status status = Status::ok;
        bool searched = false;
        std::exception_ptr error;   // an error of the engine in the search of the partition
        SelfSearch search;
    };
    std::vector<PartitionInput> inputs(labels.size());
    std::vector<size_t> to_build;
    std::vector<char> unsearchable(labels.size(), 0);   // (the partition that stops the loop: k_density < 1)
    {
        std::vector<std::vector<int64_t>> member_lists(labels.size());
        for (int64_t i = 0; i < cells; ++i) {
            const size_t position = static_cast<size_t>(
                std::lower_bound(labels.begin(), labels.end(), plist[i]) - labels.begin());
            member_lists[position].push_back(i);
        }
        for (size_t position = 0; position < labels.size(); ++position) {
            PartitionInput& in = inputs[position];
            in.members = std::move(member_lists[position]);
            const int64_t m = static_cast<int64_t>(in.members.size());
            in.X.resize(static_cast<size_t>(d * m));
            for (int64_t j = 0; j < m; ++j) {
                in.X[j * d] = embedding[in.members[j]];
                in.X[j * d + 1] = embedding[in.members[j] + cells];
            }
            std::vector<int32_t> cl;
            for (int64_t i : in.members) cl.push_back(clusters[i]);
            std::sort(cl.begin(), cl.end());
            cl.erase(std::unique(cl.begin(), cl.end()), cl.end());
            in.k = tnx_traj::ppt::resolve_center_count(static_cast<int64_t>(cl.size()), m, settings.ncenter);
            const int64_t k_density = density_query_count(m, kMonocleNnK);
            const int64_t k_connect = connection_query_count(m);
            in.shared_connect = settings.close_loop && k_connect >= 3;
            if (k_density < 1) {
                in.status = Status::unsupported;
                unsearchable[position] = 1;
                break;   // the loop below stops here
            }
            in.k_search = in.shared_connect ? std::max(k_density, k_connect) : k_density;
            in.finite_rows = device_searchable(in.X.data(), m);
            if (!(exact_search && in.finite_rows)) to_build.push_back(position);
        }
    }
    // Build the largest partition first so smaller partitions can overlap with its index construction.
    constexpr size_t kAlone = size_t{1} << 15;
    size_t alone = labels.size();   // (the largest partition with an index when it is searched alone)
    if (!to_build.empty()) {
        size_t first = 0;
        for (size_t b = 1; b < to_build.size(); ++b)
            if (inputs[to_build[b]].members.size() > inputs[to_build[first]].members.size()) first = b;
        if (to_build[first] != to_build.front() && inputs[to_build[first]].members.size() >= kAlone)
            alone = to_build[first];
        std::rotate(to_build.begin(), to_build.begin() + static_cast<std::ptrdiff_t>(first),
                    to_build.begin() + static_cast<std::ptrdiff_t>(first) + 1);
    }
    // The builds run on worker threads (tenex_threads::start), each with the default floating-point state
    // of HostArithmeticScope (that of the scope of the calling thread), and on the calling thread for an
    // index that no worker has taken when the loop needs it. A worker takes the first index of the order that no thread has taken. The calling thread asks
    // for a stop (stop_requested) before each partition and, while it waits for an index, at least every
    // 20 ms: a stop ends the call after the indices that are being built. A worker that cannot start
    // leaves its builds to the others and to the calling thread.
    TNX_M3_STAGE("setup");
    // Cap host-side lookahead k-means assignment to small cell-center pair counts so it stays overlapped.
    constexpr int64_t kAheadPairs = int64_t{1} << 22;
    auto ahead_of = [&](size_t next) {
        return next < labels.size() && !unsearchable[next] &&
               static_cast<int64_t>(inputs[next].members.size()) * inputs[next].k <= kAheadPairs &&
               coordinates_below(inputs[next].X, 0x1p60);
    };
    // (a helper thread for the Louvain draws and the next k-means: with at least two host threads, when the
    // call draws or runs the k-means of a later partition ahead)
    bool any_ahead = false;
    for (size_t next = 1; next < labels.size() && !any_ahead && !unsearchable[next - 1]; ++next)
        any_ahead = ahead_of(next);
    const bool any_draws = settings.close_loop && louvain && device_settings.louvain_draws &&
                           (device_settings.final_state || labels.size() > 1);
    const bool use_helper = device_settings.host_threads >= 2 && (any_draws || any_ahead);
    std::vector<AnnoyTrees> trees(labels.size());
    std::unique_ptr<std::atomic<bool>[]> taken(new std::atomic<bool>[labels.size()]);
    for (size_t position = 0; position < labels.size(); ++position) taken[position].store(false);
    std::vector<char> built(labels.size(), 0);   // (guarded by `mutex`)
    std::mutex mutex;
    std::condition_variable changed;
    std::atomic<bool> stop{false};
    auto take = [&](size_t position) {
        bool expected = false;
        return taken[position].compare_exchange_strong(expected, true);
    };
    auto build = [&](size_t position) {
        PartitionInput& in = inputs[position];
        const int64_t m = static_cast<int64_t>(in.members.size());
        const Status status =
            in.finite_rows ? build_annoy_trees(in.X.data(), m, kNTrees, kAnnoySeed, &trees[position])
                           : self_search(in.X.data(), d, m, in.k_search, search_k, kNTrees, kAnnoySeed, 1, &in.search);
        {
            const std::lock_guard<std::mutex> lock(mutex);
            in.status = status;
            built[position] = 1;
        }
        changed.notify_all();
    };
    auto worker = [&]() {
        const tnx_traj::HostArithmeticScope arithmetic;   // (the default state of the calling thread's scope)
        for (size_t b = 0; b < to_build.size() && !stop.load(); ++b)
            if (take(to_build[b])) build(to_build[b]);
    };
    std::vector<std::thread> threads;
    const tenex_threads::JoinOnExit join(threads, [&] { stop.store(true); });
    {
        // (beside the calling thread, which runs the partitions and builds the indices that no worker took,
        // and the helper of the Louvain draws and the next k-means when a call can use it)
        const int64_t workers = std::min<int64_t>(device_settings.host_threads - 1 - (use_helper ? 1 : 0),
                                                  static_cast<int64_t>(to_build.size()));
        int64_t started = 0;
        for (; started < workers; ++started) {
            try {
                tenex_threads::start(threads, worker);
            } catch (const std::system_error&) {
                break;   // (the started workers and the calling thread take every build)
            }
        }
        if (device_settings.build_workers) *device_settings.build_workers = started;
    }
    auto stop_asked = [&]() { return device_settings.stop_requested && device_settings.stop_requested(); };
    // The index of `position` once built (by the calling thread when no thread has taken it, after asking for
    // a stop); false on a stop.
    auto wait_built = [&](size_t position) {
        if (!taken[position].load()) {
            if (stop_asked()) return false;
            if (take(position)) {
                build(position);
                return true;
            }
        }
        std::unique_lock<std::mutex> lock(mutex);
        while (!built[position]) {
            if (changed.wait_for(lock, std::chrono::milliseconds(20), [&] { return built[position] != 0; })) break;
            lock.unlock();
            const bool stopping = stop_asked();
            lock.lock();
            if (stopping) return false;
        }
        return true;
    };
    auto stopped = [&]() {
        stop.store(true);
        if (device_settings.stopped) *device_settings.stopped = true;
        return Status::internal_error;
    };

    // The k-means of the next partition runs ahead on the helper thread of a partition once the generator
    // state is that of its start (after the Louvain draws of the partition, or after its k-means when it
    // takes none), with the host form of the initial assignment (the values of the engine, kmeans_scan); its
    // status and diagnostics wait for the loop to reach that partition.
    struct KmeansAhead {
        size_t position;
        Status status = Status::ok;
        tnx_traj::kmeans::InitResult init;
        Diagnostics diagnostics;
    };
    KmeansAhead ahead;
    ahead.position = labels.size();
    tnx_traj::kmeans::InitialAssignment host_assignment;
    host_assignment.grid_scan = true;
    auto run_ahead = [&](size_t next) {
        const PartitionInput& later = inputs[next];
        const int64_t count = static_cast<int64_t>(later.members.size());
        tnx_traj::kmeans::InitSettings settings_ahead;
        settings_ahead.center_count = later.k;
        settings_ahead.threads = 1;
        settings_ahead.assignment = &host_assignment;
        ahead.init = tnx_traj::kmeans::InitResult();
        ahead.diagnostics = Diagnostics();
        ahead.status = tnx_traj::kmeans::kmeans_partition(later.X.data(), d, count,
                                                          density_query_count(count, kMonocleNnK) - 1, settings_ahead,
                                                          state, &ahead.init, &ahead.diagnostics);
        ahead.position = next;
    };

    std::vector<double> Yall;
    NamedGraph pg;
    int64_t Ktot = 0;
    out->partitions.reserve(labels.size());
    for (size_t position = 0; position < labels.size(); ++position) {
        const int32_t label = labels[position];
        const bool last = position + 1 == labels.size();
        PartitionInput& in = inputs[position];
        if (unsearchable[position]) return in.status;
        if (device_settings.stop_requested && device_settings.stop_requested()) return stopped();
        const std::vector<int64_t>& members = in.members;
        const int64_t m = static_cast<int64_t>(members.size());
        const std::vector<double>& X = in.X;
        const int64_t k = in.k;
        const bool shared_connect = in.shared_connect;
        tnx_traj::kmeans::InitSettings is;
        is.center_count = k;
        is.threads = 1;
        EngineAssignment on_engine;
        on_engine.engine = &engine;
        tnx_traj::kmeans::InitialAssignment assignment;
        assignment.context = &on_engine;
        assignment.assign = &assign_on_engine;
        assignment.grid_scan = true;
        is.assignment = &assignment;
        tnx_traj::kmeans::InitResult init;
        // The k-means first, while the index may still be built, for coordinates of at most 2^60 (which
        // keep the binary32 neighbor distances finite, the rule that initialize_partition checks before
        // its k-means), as on the exact path. An error of the neighbor steps still comes first: the
        // diagnostics of the k-means are then dropped, and so is an error of the engine in the k-means.
        // (the diagnostics of the k-means join the others once the search succeeded; a stop before the search
        // drops them, the exact path runs the k-means after it)
        const bool kmeans_first = coordinates_below(X, 0x1p60);
        Status kmeans_status = Status::ok;
        Diagnostics kmeans_diagnostics, before_kmeans;   // (before_kmeans: initialize_partition below)
        if (kmeans_first && ahead.position == position) {
            kmeans_status = ahead.status;
            init = std::move(ahead.init);
            kmeans_diagnostics = std::move(ahead.diagnostics);
            ahead.position = labels.size();
        } else if (kmeans_first) {
            TNX_M3_STAGE("density");
            kmeans_status = tnx_traj::kmeans::kmeans_partition(X.data(), d, m, density_query_count(m, kMonocleNnK) - 1,
                                                               is, state, &init, &kmeans_diagnostics);
            TNX_M3_STAGE("kmeans");
        }
        // the neighbors of the partition
        std::exception_ptr search_error;
        if (in.finite_rows && exact_search) {
            try {
                engine.exact_neighbors(X.data(), m, in.k_search, &in.search);
            } catch (...) {
                search_error = std::current_exception();
            }
        } else if (!in.searched) {
            if (!wait_built(position)) return stopped();
            TNX_M3_STAGE("knn.build");
            if (in.status == Status::ok && in.finite_rows) {
                // the partitions searched with this one: none for the largest partition when it is searched
                // alone, else the later ones with indices on the engine but that one (up to the partition that
                // stops the loop); the indices that no worker took are built first, then those being built
                // awaited
                std::vector<size_t> later;
                for (size_t next = position + 1; position != alone && next < labels.size(); ++next) {
                    if (unsearchable[next]) break;
                    if (next != alone && inputs[next].finite_rows) later.push_back(next);
                }
                for (const size_t next : later)
                    if (!taken[next].load() && !wait_built(next)) return stopped();
                std::vector<size_t> group = {position};
                for (const size_t next : later) {
                    if (!wait_built(next)) return stopped();
                    if (inputs[next].status == Status::ok) group.push_back(next);
                }
                TNX_M3_STAGE("knn.build");
                // (an error of the search of the group as a whole is the error of each of its partitions,
                // raised when the loop reaches it: first this one)
                std::vector<SelfSearch> searches;
                std::vector<std::exception_ptr> errors;
                try {
                    std::vector<IndexNodes> views;
                    for (const size_t g : group)
                        views.push_back(trees_view(trees[g], inputs[g].X.data(), inputs[g].k_search, search_k));
                    engine.annoy_search(views, &searches, &errors);
                    if (device_settings.searches) {
                        device_settings.searches[0] += 1;
                        device_settings.searches[1] =
                            std::max<int64_t>(device_settings.searches[1], static_cast<int64_t>(group.size()));
                    }
                } catch (...) {
                    searches.assign(group.size(), SelfSearch());
                    errors.assign(group.size(), std::current_exception());
                }
                for (size_t x = 0; x < group.size(); ++x) {
                    inputs[group[x]].search = std::move(searches[x]);
                    inputs[group[x]].error = errors[x];
                    inputs[group[x]].searched = true;
                    trees[group[x]] = AnnoyTrees();
                }
            }
            TNX_M3_STAGE("knn.search");
        }
        if (in.error) search_error = in.error;
        // (a stop asked for while the indices were built, or while this partition waited for them, ends the
        // call here, before the rest of the partition)
        if (stop_asked()) return stopped();
        if (!in.finite_rows && device_settings.host_searches) ++*device_settings.host_searches;
        const SelfSearch& search = in.search;
        std::vector<double> nn_dist;
        int64_t q = 0;
        st = in.status;
        if (st == Status::ok && !search_error) st = density_knn_from_search(search, kMonocleNnK, &nn_dist, &q);
        if (st != Status::ok || search_error) {
            if (search_error) std::rethrow_exception(search_error);
            return st;
        }
        // (an error of the engine in the k-means drops the diagnostics of the k-means, which ran on stand-in
        // assignments after it)
        if (kmeans_first) {
            if (on_engine.error) std::rethrow_exception(on_engine.error);
            if (!merge_diagnostics(kmeans_diagnostics, kmeans_status, diagnostics)) return kmeans_status;
            st = tnx_traj::kmeans::medoid_partition(X.data(), d, m, nn_dist.data(), q, is, &init);
        } else {
            if (diagnostics) before_kmeans = *diagnostics;
            TNX_M3_STAGE("density");
            st = tnx_traj::kmeans::initialize_partition(X.data(), d, m, nn_dist.data(), q, is, state, &init,
                                                        diagnostics);
            TNX_M3_STAGE("kmeans");
            if (on_engine.error) {
                if (diagnostics) *diagnostics = before_kmeans;
                std::rethrow_exception(on_engine.error);
            }
        }
        if (st != Status::ok) return st;
        out->partitions.emplace_back();
        PartitionTrace& pt = out->partitions.back();
        pt.kmeans_cluster = init.kmeans.cluster;
        pt.kmeans_centers = init.kmeans.centers;
        pt.medioids = init.medioids;
        pt.C0 = init.initial_centers;
        pt.rng_at_core_entry = init.state_after;
        const int64_t K = static_cast<int64_t>(init.initial_centers.size()) / d;
        if (K < 1 || static_cast<int64_t>(init.medoid_cells.size()) != K) return Status::internal_error;
        std::vector<std::string> mnames;
        for (int64_t j = 0; j < K; ++j) {
            const int32_t c = init.medoid_cells[j];
            if (c < 1 || c > m) return Status::internal_error;
            mnames.push_back(names[members[c - 1]]);
        }
        // With loop closure the connection graph comes first, and the Louvain draws (on the host, from the
        // graph and the generator state only) run on a helper thread beside SimplePPT and the tip connections
        // (which take no random draws); the statuses and diagnostics keep the order of the exact path:
        // SimplePPT, the finite principal points, the graph, the draws, the tip connections.
        std::vector<std::pair<int32_t, int32_t>> edges;
        Status graph_status = Status::ok, louvain_status = Status::ok;
        Diagnostics graph_diagnostics;
        std::exception_ptr graph_error, tips_error;   // (errors of the engine, raised in the order of their steps)
        std::vector<std::thread> helper;
        const tenex_threads::JoinOnExit join_helper(helper, [] {});
        if (settings.close_loop) {
            TNX_M3_STAGE("ppt.host");
            if (shared_connect) {
                graph_status = connection_graph_from_search(search, &edges, &graph_diagnostics);
            } else if (exact_search && device_searchable(X.data(), m)) {
                try {
                    SelfSearch connect;
                    engine.exact_neighbors(X.data(), m, connection_query_count(m), &connect);
                    graph_status = connection_graph_from_search(connect, &edges, &graph_diagnostics);
                } catch (...) {
                    graph_error = std::current_exception();
                    graph_status = Status::internal_error;
                }
            } else {
                graph_status = connection_graph_k(X.data(), d, m, search_k, kNTrees, kAnnoySeed, &edges,
                                                  &graph_diagnostics);
            }
            TNX_M3_STAGE("connect.graph");
        }
        {
            // the helper: the Louvain draws of this partition, then the k-means of the next one
            const bool draws = settings.close_loop && graph_status == Status::ok && louvain &&
                               device_settings.louvain_draws && (device_settings.final_state || !last);
#if defined(TNX_TRAJ_WITH_LOUVAIN)
            // (the draws are not needed, their scope still applies)
            if (settings.close_loop && graph_status == Status::ok && louvain && !draws &&
                !tnx_traj::louvain::within_scope(m, static_cast<uint64_t>(edges.size())))
                louvain_status = Status::unsupported;
#endif
            const bool next_ahead = graph_status == Status::ok && louvain_status == Status::ok && ahead_of(position + 1);
            if (draws || next_ahead) {
                auto task = [&, draws, next_ahead]() {
                    const tnx_traj::HostArithmeticScope arithmetic;
                    if (draws) louvain_status = louvain(m, edges, state, nullptr);
                    if (next_ahead && louvain_status == Status::ok) run_ahead(position + 1);
                };
                // (the tasks scheduled beside the partition: on the helper, or on the calling thread without one)
                if (device_settings.helper_tasks) {
                    device_settings.helper_tasks[0] += draws ? 1 : 0;
                    device_settings.helper_tasks[1] += next_ahead ? 1 : 0;
                }
                if (!use_helper) {
                    task();
                } else {
                    try {
                        tenex_threads::start(helper, task);
                        if (device_settings.helper_tasks) device_settings.helper_tasks[2] += 1;
                    } catch (const std::system_error&) {
                        task();   // (on the calling thread when no helper starts)
                    }
                }
            }
        }
        tnx_traj::ppt::PptParams pp;
        pp.maxiter = settings.maxiter;
        pp.eps = settings.eps;
        pp.gamma = settings.gamma;
        pp.sigma = settings.sigma;
        tnx_traj::ppt::PptResult ppt;
        std::vector<TreeEdge> tree_edges;
        // SimplePPT on the engine, or with the exact host arithmetic where Monocle 3 with a multi-threaded
        // OpenBLAS computes on one thread (host_simpleppt) and for a partition that simpleppt_device leaves to
        // it (ExactReason: sigma or gamma not positive, norms that are not finite or come near the overflow, a
        // status of its own quantities, a center update at a zero pivot, the condition threshold or a non-finite
        // product, the test switch): the exact path decides from the start
        // In reference mode the host owns SimplePPT from C0 onward. Even an ulp
        // in a center update can change the next tree when points coincide.
        bool exact_decides = device_settings.reference_simpleppt || host_simpleppt(m, K);
        if (!exact_decides) {
            st = simpleppt_device(engine, X.data(), m, pt.C0.data(), K, pp, &ppt, diagnostics, &tree_edges,
                                  &exact_decides, device_settings.exact_decides_at, *device_settings.blas);
            if (st != Status::ok) return st;
        }
        if (exact_decides) {
            // Reserve the threads already assigned to index builds and the helper.
            pp.threads = device_settings.reference_simpleppt
                ? std::max<int64_t>(1, device_settings.host_threads - static_cast<int64_t>(threads.size())
                                       - static_cast<int64_t>(use_helper))
                : 1;
            const tnx_traj::HostThreads ppt_threads(pp.threads);
            pp.keep_assignment = false;
            ppt = tnx_traj::ppt::PptResult();
            tree_edges.clear();
            st = tnx_traj::ppt::simpleppt(*device_settings.blas, X.data(), d, m, pt.C0.data(), K, pp, &ppt,
                                          diagnostics);
            if (st != Status::ok) return st;
            for (int64_t j = 0; j < K; ++j)
                for (int64_t i = j + 1; i < K; ++i)
                    if (ppt.tree_weights[i + j * K] != 0.0) tree_edges.push_back({j, i, 0.0});
        }
        TNX_M3_STAGE("ppt.host");
        pt.C = std::move(ppt.centers);
        pt.W = std::move(ppt.tree_weights);
        pt.objectives = std::move(ppt.objectives);
        const double* tree = pt.W.data();
        if (settings.close_loop) {
            if (!all_finite(pt.C.data(), static_cast<size_t>(d * K)))
                return unsupported(diagnostics, "partition " + std::to_string(label) +
                                                ": the principal points are not finite");
            if (graph_error) std::rethrow_exception(graph_error);
            if (!merge_diagnostics(graph_diagnostics, graph_status, diagnostics)) return graph_status;
            Diagnostics tips_diagnostics;
            Status tips_status = Status::ok;
            try {
                tips_status = connect_tips_device(engine, pt.C.data(), tree_edges, K, pt.kmeans_cluster, edges, m,
                                                  settings, &pt.loop_tree, &tips_diagnostics);
            } catch (...) {
                tips_error = std::current_exception();
            }
            TNX_M3_STAGE("connect.tips");
            tenex_threads::join_all(helper);
            TNX_M3_STAGE("connect.louvain");
            if (louvain_status != Status::ok) return louvain_status;
            if (tips_error) std::rethrow_exception(tips_error);
            if (!merge_diagnostics(tips_diagnostics, tips_status, diagnostics)) return tips_status;
            tree = pt.loop_tree.data();
        }
        std::vector<int64_t> keep_idx(static_cast<size_t>(K));
        std::iota(keep_idx.begin(), keep_idx.end(), 0);
        int64_t Kf = K;
        if (settings.prune_graph) {
            st = prune_tree(pt.W.data(), tree, K, mnames, settings.minimal_branch_len, &pt.pruned_tree,
                            &pt.pruned_names);
            if (st != Status::ok) return st;
            tree = pt.pruned_tree.data();
            Kf = static_cast<int64_t>(pt.pruned_names.size());
            std::unordered_map<std::string, int64_t> pos;
            for (int64_t j = 0; j < K; ++j) pos.emplace(mnames[j], j);
            keep_idx.resize(static_cast<size_t>(Kf));
            for (int64_t j = 0; j < Kf; ++j) keep_idx[j] = pos.at(pt.pruned_names[j]);
        }
        for (int64_t j = 0; j < Kf; ++j) {
            if (tree[j + j * Kf] != 0.0)
                return unsupported(diagnostics, "partition " + std::to_string(label) +
                                                ": the principal graph has a self-loop");
            Yall.push_back(pt.C[keep_idx[j] * d]);
            Yall.push_back(pt.C[keep_idx[j] * d + 1]);
            pg.vertex_names.push_back(y_name(Ktot + j));
        }
        append_tree_edges(tree, Kf, Ktot, &pg.edges);
        Ktot += Kf;
        inputs[position] = PartitionInput();   // its cells, coordinates and neighbors are no longer needed
    }
    pg = graph_union({pg});
    // (principal points that are not finite, which the exact path projects without loop closure: its
    // projection and ordering on the host)
    if (!all_finite(Yall.data(), Yall.size()))
        return project_graph_and_order(Yall.data(), pg, embedding, cells, partitions, roots, names, out, diagnostics);
    TNX_M3_STAGE("prune");
    st = project_graph_and_order_device(engine, Yall.data(), pg, embedding, cells, partitions, roots, names,
                                        cell_names != nullptr, out, diagnostics);
    TNX_M3_STAGE("order");
    TNX_M3_STAGE_REPORT();
    return st;
}

// ---------------------------------------------------------------- checks for the tests

namespace {

// The edges (first, second, weight) sorted by their ends, as (first, second) pairs with first < second and
// their weights in that order.
void sorted_edges(std::vector<std::tuple<int64_t, int64_t, double>> edges, std::vector<int64_t>* pairs,
                  std::vector<double>* weights) {
    for (auto& e : edges)
        if (std::get<0>(e) > std::get<1>(e)) std::swap(std::get<0>(e), std::get<1>(e));
    std::sort(edges.begin(), edges.end(), [](const auto& u, const auto& v) {
        return std::make_pair(std::get<0>(u), std::get<1>(u)) < std::make_pair(std::get<0>(v), std::get<1>(v));
    });
    pairs->clear();
    weights->clear();
    for (const auto& e : edges) {
        pairs->push_back(std::get<0>(e));
        pairs->push_back(std::get<1>(e));
        weights->push_back(std::get<2>(e));
    }
}

// The cost matrix of SimplePPT of the exact path (simpleppt.cpp) written out apart from exact_cost_matrix:
// C^T C of its BLAS in one call of the level-3 driver where it takes the product (its operands checked
// first; *driver = true), else matrix_product; then (norm_c[j] + norm_c[i]) - 2 p, every cost checked.
// work: K x K column-major.
Status written_out_costs(const tnx_traj::ppt::BlasLapack& blas, const double* C, const double* norm_c, int64_t K,
                         std::vector<double>* work, bool* driver) {
    *driver = false;
    if (!all_finite(norm_c, static_cast<size_t>(K))) return Status::unsupported;
    std::vector<double> c_t(static_cast<size_t>(2 * K));
    work->assign(static_cast<size_t>(K) * static_cast<size_t>(K), 0.0);
    for (int64_t k = 0; k < K; ++k) {
        c_t[k] = C[2 * k];
        c_t[k + K] = C[2 * k + 1];
    }
    *driver = blas.dgemm_nn_part != nullptr && blas.dgemm_nn_takes_driver != nullptr &&
              K <= std::numeric_limits<int>::max() && blas.dgemm_nn_takes_driver(K, K, 2);
    if (*driver) {
        if (!all_finite(c_t.data(), c_t.size()) || !all_finite(C, static_cast<size_t>(2 * K))) return Status::unsupported;
        blas.dgemm_nn_part(K, K, 2, 1.0, c_t.data(), K, C, 2, work->data(), K, 0, K, 0, K, 0, 2);
    } else {
        const Status st = tnx_traj::ppt::matrix_product(blas, c_t.data(), K, 2, C, K, work->data());
        if (st != Status::ok) return st;
    }
    for (int64_t j = 0; j < K; ++j)
        for (int64_t i = 0; i < K; ++i) {
            const size_t p = static_cast<size_t>(i + j * K);
            (*work)[p] = (norm_c[j] + norm_c[i]) - 2.0 * (*work)[p];
            if (!std::isfinite((*work)[p])) return Status::unsupported;
        }
    return Status::ok;
}

void sorted_pairs(std::vector<std::pair<int64_t, int64_t>> pairs, std::vector<int64_t>* out) {
    for (auto& p : pairs)
        if (p.first > p.second) std::swap(p.first, p.second);
    std::sort(pairs.begin(), pairs.end());
    out->clear();
    for (const auto& p : pairs) {
        out->push_back(p.first);
        out->push_back(p.second);
    }
}

}  // namespace

void check_spanning_tree(Engine& engine, const tnx_traj::ppt::BlasLapack& blas, const double* C, int64_t K,
                         StepCheck* out) {
    *out = StepCheck();
    std::vector<double> norm_c(static_cast<size_t>(K));
    tnx_traj::ppt::colmajor_col_sums_squared(C, 2, K, norm_c.data());
    std::vector<TreeEdge> tree;
    Diagnostics diagnostics;
    int form = -1;
    if (!all_finite(norm_c.data(), norm_c.size()))
        out->status_a = Status::unsupported;   // (as the exact path before its cost matrix)
    else
        out->status_a = spanning_tree(engine, blas, C, norm_c.data(), K, &tree, &diagnostics, &form);
    out->message_a = diagnostics.message;
    std::vector<std::tuple<int64_t, int64_t, double>> a;
    for (const TreeEdge& e : tree) a.emplace_back(e.first, e.second, e.weight);
    std::vector<double> weights;
    sorted_edges(a, &out->a, &weights);
    out->x.assign(1, static_cast<double>(form));
    out->x.insert(out->x.end(), weights.begin(), weights.end());
    // the exact path (simpleppt.cpp), written out here apart (written_out_costs), then its in-place transpose and
    // tnx_traj::mst on the row-major form
    std::vector<double> work;
    bool driver = false;
    out->status_b = written_out_costs(blas, C, norm_c.data(), K, &work, &driver);
    out->y.assign(1, driver ? 1.0 : 0.0);
    if (out->status_b != Status::ok) return;
    for (int64_t j = 0; j < K; ++j)
        for (int64_t i = j + 1; i < K; ++i) std::swap(work[static_cast<size_t>(i + j * K)], work[static_cast<size_t>(j + i * K)]);
    tnx_traj::mst::Tree found;
    out->status_b = tnx_traj::mst::minimum_spanning_tree(work.data(), K, tnx_traj::mst::Catalog::lower, &found);
    if (out->status_b == Status::reference_error) out->message_b = k_empty_graph_message;
    std::vector<std::tuple<int64_t, int64_t, double>> b;
    for (const tnx_traj::mst::Edge& e : found.edges) b.emplace_back(e.first, e.second, e.weight);
    sorted_edges(b, &out->b, &weights);
    out->y.insert(out->y.end(), weights.begin(), weights.end());
}

void check_costs(Engine& engine, const tnx_traj::ppt::BlasLapack& blas, const double* C, int64_t K, StepCheck* out) {
    *out = StepCheck();
    std::vector<double> norm_c(static_cast<size_t>(K));
    tnx_traj::ppt::colmajor_col_sums_squared(C, 2, K, norm_c.data());
    std::vector<double> work;
    bool driver = false;
    out->status_b = written_out_costs(blas, C, norm_c.data(), K, &work, &driver);
    ProductTail tail;
    out->status_a = product_tail(blas, C, K, &tail);
    out->y = {driver ? 1.0 : 0.0, static_cast<double>(tail.first), static_cast<double>(tail.count)};
    if (out->status_a != Status::ok || out->status_b != Status::ok) return;
    std::vector<double> device;
    engine.pair_costs(C, norm_c.data(), K, tail, 0, K, &device);
    ProductTail none;
    none.first = K;
    int64_t engine_differ = 0, host_differ = 0, chain_differ = 0, forms_differ = 0;
    auto differs = [](double u, double v) { return std::memcmp(&u, &v, sizeof u) != 0; };
    for (int64_t r = 0; r < K; ++r)
        for (int64_t c = 0; c <= r; ++c) {
            const double exact = work[static_cast<size_t>(r + c * K)];   // Phi(r, c), column-major
            // (the engine in both orders of the pair)
            if (differs(device[static_cast<size_t>(r * K + c)], exact) ||
                differs(device[static_cast<size_t>(c * K + r)], exact)) {
                if (++engine_differ <= 100) {
                    out->a.push_back(r);
                    out->a.push_back(c);
                }
            }
            if (differs(tree_cost(C, norm_c.data(), tail, r, c), exact)) {
                if (++host_differ <= 100) {
                    out->b.push_back(r);
                    out->b.push_back(c);
                }
            }
            const double chain = tree_cost(C, norm_c.data(), none, r, c);
            if (differs(chain, exact)) ++chain_differ;
            if (r >= tail.first) {
                // (the cost with the two products summed apart, against the chain, in the rows of the tail)
                const double apart = (C[2 * r] * C[2 * c]) + (C[2 * r + 1] * C[2 * c + 1]);
                if (differs((norm_c[c] + norm_c[r]) - 2.0 * apart, chain)) ++forms_differ;
            }
        }
    out->x = {static_cast<double>(K * (K + 1) / 2), static_cast<double>(engine_differ), static_cast<double>(host_differ),
              static_cast<double>(chain_differ), static_cast<double>(forms_differ)};
}

void check_connect_tips(Engine& engine, const double* C, int64_t K, const std::vector<TreeEdge>& tree,
                        const std::vector<int32_t>& kmeans_cluster,
                        const std::vector<std::pair<int32_t, int32_t>>& connection_edges, int64_t m,
                        const ExactSettings& s, StepCheck* out) {
    *out = StepCheck();
    Diagnostics device, exact;
    out->status_a = connect_tips_device(engine, C, tree, K, kmeans_cluster, connection_edges, m, s, &out->x, &device);
    out->message_a = device.message;
    std::vector<double> W(static_cast<size_t>(K) * static_cast<size_t>(K), 0.0);
    for (const TreeEdge& e : tree) W[e.first + e.second * K] = W[e.second + e.first * K] = 1.0;
    out->status_b = connect_tips_with_graph(C, W.data(), K, kmeans_cluster, connection_edges, m, s, &out->y, &exact);
    out->message_b = exact.message;
}

void check_projection(Engine& engine, const double* Y, int64_t K, const std::vector<std::pair<int64_t, int64_t>>& edges,
                      const double* embedding, int64_t cells, const std::vector<int32_t>& partitions,
                      const std::vector<int64_t>& roots, StepCheck* out) {
    *out = StepCheck();
    NamedGraph pg;
    for (int64_t k = 0; k < K; ++k) pg.vertex_names.push_back(y_name(k));
    pg.edges = edges;
    std::vector<std::string> names(static_cast<size_t>(cells));
    for (int64_t i = 0; i < cells; ++i) names[i] = cell_name(i);
    auto text = [](const Diagnostics& d) {
        std::string all;
        for (const std::string& w : d.warnings) all += w + "\n";
        return all + d.message;
    };
    ExactResult device, exact;
    Diagnostics on_device, on_host;
    out->status_a = project_graph_and_order_device(engine, Y, pg, embedding, cells, partitions, roots, names, false,
                                                   &device, &on_device);
    out->message_a = text(on_device);
    out->x = device.pseudotime;
    out->a.assign(device.closest_vertex.begin(), device.closest_vertex.end());
    out->status_b = project_graph_and_order(Y, pg, embedding, cells, partitions, roots, names, &exact, &on_host);
    out->message_b = text(on_host);
    out->y = exact.pseudotime;
    out->b.assign(exact.closest_vertex.begin(), exact.closest_vertex.end());
}

void check_exact_search(Engine& engine, const double* X, int64_t m, int64_t k, StepCheck* out) {
    *out = StepCheck();
    SelfSearch search;
    engine.exact_neighbors(X, m, k, &search);
    out->a.assign(search.idx.begin(), search.idx.end());
    out->x = search.dist;
    std::vector<float> v(static_cast<size_t>(2 * m));
    for (int64_t i = 0; i < 2 * m; ++i) v[i] = to_binary32(X[i]);
    out->b.resize(static_cast<size_t>(m * k));
    out->y.resize(static_cast<size_t>(m * k));
    std::vector<std::pair<float, int32_t>> pairs(static_cast<size_t>(m));
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < m; ++j) {
            // (the binary32 distance of the index: the two squares added in order)
            const float t0 = v[2 * i] - v[2 * j];
            float d = 0.0f;
            d += t0 * t0;
            const float t1 = v[2 * i + 1] - v[2 * j + 1];
            d += t1 * t1;
            pairs[j] = {d, static_cast<int32_t>(j)};
        }
        std::partial_sort(pairs.begin(), pairs.begin() + k, pairs.end());
        for (int64_t j = 0; j < k; ++j) {
            out->b[i + j * m] = pairs[j].second + 1;
            out->y[i + j * m] = static_cast<double>(std::sqrt(std::max(pairs[j].first, 0.0f)));
        }
    }
}

void check_annoy_search(Engine& engine, const std::vector<const double*>& X, const std::vector<int64_t>& m,
                        int64_t k, StepCheck* out) {
    *out = StepCheck();
    const int64_t search_k = 2 * static_cast<int64_t>(kNTrees) * kMonocleNnK;
    std::vector<AnnoyTrees> trees(X.size());
    std::vector<IndexNodes> views;
    for (size_t p = 0; p < X.size(); ++p) {
        out->status_a = build_annoy_trees(X[p], m[p], kNTrees, kAnnoySeed, &trees[p]);
        if (out->status_a != Status::ok) return;
        views.push_back(trees_view(trees[p], X[p], std::min(k, m[p]), search_k));
    }
    std::vector<SelfSearch> device;
    std::vector<std::exception_ptr> errors;
    engine.annoy_search(views, &device, &errors);
    for (const std::exception_ptr& error : errors)
        if (error) std::rethrow_exception(error);
    for (size_t p = 0; p < X.size(); ++p) {
        SelfSearch host;
        out->status_b = self_search(X[p], 2, m[p], std::min(k, m[p]), search_k, kNTrees, kAnnoySeed, 1, &host);
        if (out->status_b != Status::ok) return;
        out->a.insert(out->a.end(), device[p].idx.begin(), device[p].idx.end());
        out->a.insert(out->a.end(), device[p].found.begin(), device[p].found.end());
        out->x.insert(out->x.end(), device[p].dist.begin(), device[p].dist.end());
        out->b.insert(out->b.end(), host.idx.begin(), host.idx.end());
        out->b.insert(out->b.end(), host.found.begin(), host.found.end());
        out->y.insert(out->y.end(), host.dist.begin(), host.dist.end());
    }
}

void check_tree_solve(const tnx_traj::ppt::BlasLapack& blas, const std::vector<TreeEdge>& tree,
                      const double* col_p, int64_t K, double gamma, const double* B, StepCheck* out) {
    *out = StepCheck();
    out->x.assign(static_cast<size_t>(2 * K), 0.0);
    out->y.assign(static_cast<size_t>(2 * K), 0.0);
    Diagnostics a, b;
    bool exact_decides = false;
    out->status_a = solve_tree_system(tree, col_p, K, gamma, B, out->x.data(), &exact_decides);
    out->message_a = a.message;
    out->a.assign(1, exact_decides ? 1 : 0);   // (whether the exact path decides this update)
    out->status_b = exact_center_update(blas, tree, col_p, K, gamma, B, out->y.data(), &b);
    out->message_b = b.message;
}

void check_tip_connections(int64_t vertex_count, const std::vector<std::pair<int32_t, int32_t>>& edges,
                           const std::vector<int32_t>& membership, const std::vector<char>& tip, double qval,
                           StepCheck* out) {
    *out = StepCheck();
    TipConnections sparse;
    out->status_a = sparse_tip_connections(vertex_count, edges, membership, tip, qval, &sparse, nullptr);
    sorted_pairs(sparse.pairs, &out->a);
    out->a.push_back(sparse.any_zero ? 1 : 0);
    tnx_traj::ppt::PartitionStats stats;
    out->status_b = tnx_traj::ppt::compute_partition_stats(vertex_count, edges, membership, qval, &stats, nullptr, 1);
    if (out->status_b != Status::ok) return;
    const TipConnections dense = select_tip_connections(stats.q, stats.modules, tip, qval);
    sorted_pairs(dense.pairs, &out->b);
    out->b.push_back(dense.any_zero ? 1 : 0);
}

void check_simpleppt(Engine& engine, const tnx_traj::ppt::BlasLapack& blas, const double* X, int64_t m,
                     const double* C0, int64_t K, const tnx_traj::ppt::PptParams& params, int64_t decide_at,
                     StepCheck* out) {
    *out = StepCheck();
    tnx_traj::ppt::PptParams pp = params;
    pp.threads = 1;
    pp.keep_assignment = false;
    tnx_traj::ppt::PptResult device, exact;
    Diagnostics a, b;
    std::vector<TreeEdge> tree;
    bool exact_decides = false;
    ExactReason reason = ExactReason::none;
    out->status_a = simpleppt_device(engine, X, m, C0, K, pp, &device, &a, &tree, &exact_decides, decide_at, blas,
                                     &reason);
    out->message_a = a.message;
    out->a = {exact_decides ? 1 : 0, static_cast<int64_t>(reason)};
    if (out->status_a == Status::ok && !exact_decides) out->x = device.centers;
    out->status_b = tnx_traj::ppt::simpleppt(blas, X, 2, m, C0, K, pp, &exact, &b);
    out->message_b = b.message;
    out->y = exact.centers;
}

void check_soft_assign(Engine& engine, const double* X, int64_t m, const double* C, int64_t K, double sigma,
                       StepCheck* out) {
    *out = StepCheck();
    std::vector<double> norm_x(static_cast<size_t>(m)), norm_c(static_cast<size_t>(K));
    tnx_traj::ppt::colmajor_col_sums_squared(X, 2, m, norm_x.data());
    tnx_traj::ppt::colmajor_col_sums_squared(C, 2, K, norm_c.data());
    SoftSums sums;
    engine.soft_cells(X, norm_x.data(), m);
    struct EndSoft {
        Engine& engine;
        ~EndSoft() { engine.end_soft(); }
    } end_soft{engine};
    engine.soft_assign(C, norm_c.data(), K, sigma, &sums);
    out->x = sums.col_p;
    out->x.insert(out->x.end(), sums.xp.begin(), sums.xp.end());
    out->x.push_back(sums.log_total);
    out->a = {sums.finite_distance ? 1 : 0, sums.finite_p ? 1 : 0};
    // the sums of the soft assignment in binary64, cell by cell, and the objective summed as the exact path (a
    // reference of the values, not of their rounding)
    std::vector<double> col_p(static_cast<size_t>(K), 0.0), xp(static_cast<size_t>(2 * K), 0.0), v(static_cast<size_t>(K));
    std::vector<double> log_terms(static_cast<size_t>(m));
    bool finite = true;
    for (int64_t i = 0; i < m; ++i) {
        double lowest = std::numeric_limits<double>::infinity();
        for (int64_t k = 0; k < K; ++k) {
            const double dot = std::fma(X[2 * i + 1], C[2 * k + 1], X[2 * i] * C[2 * k]);
            v[k] = (norm_x[i] + norm_c[k]) - 2.0 * dot;
            finite = finite && std::isfinite(v[k]);
            lowest = std::min(lowest, v[k]);
        }
        double row = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            const double scaled = (-(v[k] - lowest)) / sigma;
            row += scaled < kZeroExponent ? 0.0 : elem::exp_ref(scaled, true);
        }
        for (int64_t k = 0; k < K; ++k) {
            const double scaled = (-(v[k] - lowest)) / sigma;
            const double p = (scaled < kZeroExponent ? 0.0 : elem::exp_ref(scaled, true)) / row;
            col_p[k] += p;
            xp[2 * k] += X[2 * i] * p;
            xp[2 * k + 1] += X[2 * i + 1] * p;
        }
        log_terms[i] = elem::log_ref(row, true) - lowest / sigma;
    }
    const double log_total = tnx_traj::ppt::extended_sum_all(log_terms.data(), m);
    out->y = col_p;
    out->y.insert(out->y.end(), xp.begin(), xp.end());
    out->y.push_back(log_total);
    out->b = {finite ? 1 : 0, 1};
}

void check_nearest_points(Engine& engine, const double* embedding, int64_t cells, const double* Y, int64_t K,
                          const std::vector<int64_t>& point_group, const std::vector<int64_t>& cell_group,
                          StepCheck* out) {
    *out = StepCheck();
    int64_t n_groups = 0;
    for (const int64_t g : point_group) n_groups = std::max(n_groups, g + 1);
    std::vector<std::vector<int64_t>> groups(static_cast<size_t>(n_groups));
    for (int64_t k = 0; k < K; ++k) groups[point_group[k]].push_back(k);
    std::vector<int64_t> position;
    engine.nearest_points(embedding, cells, Y, groups, &cell_group, &position);
    out->a = position;
    // the first minimum, in list order, of the Euclidean distance of the exact path
    out->b.resize(static_cast<size_t>(cells));
    for (int64_t i = 0; i < cells; ++i) {
        const std::vector<int64_t>& group = groups[cell_group[i]];
        double best = std::numeric_limits<double>::infinity();
        int64_t at = -1;
        for (size_t t = 0; t < group.size(); ++t) {
            double s = 0.0;
            const double t0 = embedding[i] - Y[2 * group[t]];
            s += t0 * t0;
            const double t1 = embedding[i + cells] - Y[2 * group[t] + 1];
            s += t1 * t1;
            const double dd = std::sqrt(s);
            if (at < 0 || dd < best) {
                best = dd;
                at = static_cast<int64_t>(t);
            }
        }
        out->b[i] = at;
    }
}

void check_largest_edge(Engine& engine, const double* C, int64_t K, StepCheck* out) {
    *out = StepCheck();
    out->x = {engine.largest_tree_edge(C, K)};
    // the largest edge of a minimum spanning forest of the Euclidean distances (zero: no edge), dense Prim
    std::vector<char> in(static_cast<size_t>(K), 0);
    std::vector<double> key(static_cast<size_t>(K), std::numeric_limits<double>::infinity());
    double best = -std::numeric_limits<double>::infinity();
    auto distance = [&](int64_t a, int64_t b) {
        double s = 0.0;
        const double t0 = C[2 * a] - C[2 * b];
        s += t0 * t0;
        const double t1 = C[2 * a + 1] - C[2 * b + 1];
        s += t1 * t1;
        return std::sqrt(s);
    };
    for (int64_t root = 0; root < K; ++root) {
        if (in[root]) continue;
        key[root] = 0.0;
        for (;;) {
            int64_t v = -1;
            double kv = std::numeric_limits<double>::infinity();
            for (int64_t i = 0; i < K; ++i)
                if (!in[i] && key[i] < kv) {
                    kv = key[i];
                    v = i;
                }
            if (v < 0) break;
            in[v] = 1;
            if (v != root) best = std::max(best, kv);
            for (int64_t u = 0; u < K; ++u) {
                if (in[u]) continue;
                const double w = distance(v, u);
                if (w != 0.0 && w < key[u]) key[u] = w;
            }
        }
    }
    out->y = {best};
}

void check_kmeans_scan(Engine& engine, const double* X, int64_t m, int64_t k, int32_t seed, StepCheck* out) {
    *out = StepCheck();
    std::vector<double> xt(static_cast<size_t>(2 * m));   // m x 2, column-major
    for (int64_t i = 0; i < m; ++i) {
        xt[i] = X[2 * i];
        xt[i + m] = X[2 * i + 1];
    }
    // (the k-means of the CUDA path: the initial assignment on the engine and the pruned scan)
    EngineAssignment on_engine;
    on_engine.engine = &engine;
    tnx_traj::kmeans::InitialAssignment pruned;
    pruned.context = &on_engine;
    pruned.assign = &assign_on_engine;
    pruned.grid_scan = true;
    for (int form = 0; form < 2; ++form) {
        tnx_traj::reference_rng::RngState state;
        tnx_traj::reference_rng::RngState::from_seed(seed, &state);
        tnx_traj::kmeans::Result result;
        Diagnostics diagnostics;
        const Status st = tnx_traj::kmeans::monocle_kmeans(xt.data(), m, 2, k, 10, 1e-10, &state, &result, nullptr,
                                                           &diagnostics, 1, form == 0 ? &pruned : nullptr);
        if (form == 0 && on_engine.error) std::rethrow_exception(on_engine.error);
        (form == 0 ? out->status_a : out->status_b) = st;
        std::vector<int64_t>& cluster = form == 0 ? out->a : out->b;
        cluster.assign(result.cluster.begin(), result.cluster.end());
        (form == 0 ? out->x : out->y) = result.centers;
    }
}

}  // namespace tnx_traj::mgraph::device
