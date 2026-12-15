// Exact Monocle 3 pipeline (one or several partitions).
//
// Adapted from Monocle 3 1.4.27 (R/learn_graph.R: learn_graph, multi_component_RGE,
// connect_tips, prune_tree, project2MST, findNearestPointOnMST,
// project_point_to_line_segment; R/order_cells.R: order_cells,
// extract_general_graph_ordering) (MIT license); notice below.
//
//   MIT License. YEAR: 2019. COPYRIGHT HOLDER: Cole Trapnell (monocle3 DESCRIPTION:
//   "License: MIT + file LICENSE").
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this
//   software and associated documentation files (the "Software"), to deal in the Software
//   without restriction, including without limitation the rights to use, copy, modify,
//   merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
//   permit persons to whom the Software is furnished to do so, subject to the following
//   conditions:
//   The above copyright notice and this permission notice shall be included in all copies
//   or substantial portions of the Software.
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
//   INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
//   PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
//   HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
//   CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE
//   OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// Numerical and ordering rules of this file (with them the outputs equal those of
// the Monocle 3 1.4.27 reference):
//   - Euclidean distance: the squared coordinate differences are summed from 0 in
//     coordinate order in binary64 (each difference and square rounded), then the square
//     root is taken.
//   - Sums of several terms: binary80 accumulation from +0, one rounding to binary64
//     (tnx_traj::curve::extended_sum).
//   - Position of a minimum or maximum: the first one.
//   - Row ordering: stable, character keys compared byte by byte (C locale).
//   - "Y_<k>" vertex names are ordered by their bytes.

#include "monocle3_pipeline.h"
#include "monocle3_scope.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

#include "../curve/curve_reductions.h"
#include "../reference_rng/graph_initialization.h"
#include "../reference_rng/hartigan_wong_kmeans.h"
#include "../principal_graph/partition_stats.h"
#include "../principal_graph/simpleppt.h"
#include "../../thread_group.h"
#include "../common/host_loops.h"
#if defined(TNX_TRAJ_WITH_LOUVAIN)
#include "../louvain_rng/louvain_rng.h"
#endif

namespace tnx_traj::mgraph {
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr int64_t kMonocleNnK = 25;      // learn_graph nn.k default
constexpr int32_t kNTrees = 50;           // Monocle's Annoy n_trees default
constexpr int32_t kAnnoySeed = 42;        // Monocle's Annoy seed default

// Euclidean distance between two d-vectors (strides given), by the rule above.
double euclidean_distance_strided(const double* a, int64_t sa, const double* b, int64_t sb, int64_t d) {
    double s = 0.0;
    for (int64_t k = 0; k < d; ++k) {
        const double t = a[k * sa] - b[k * sb];
        s += t * t;
    }
    return std::sqrt(s);
}

// Sum of two terms (binary80 accumulation from +0, one rounding).
double extended_sum_of_two(double x, double y) {
    const double v[2] = {x, y};
    return tnx_traj::curve::extended_sum(v, 2, 1, false);
}

std::string y_name(int64_t k) { return "Y_" + std::to_string(k + 1); }

bool all_finite(const double* x, int64_t n) {
    for (int64_t i = 0; i < n; ++i)
        if (!std::isfinite(x[i])) return false;
    return true;
}

// Whether every value of x is at most bound in magnitude.
bool coordinates_below(const std::vector<double>& x, double bound) {
    for (const double v : x)
        if (!(std::fabs(v) <= bound)) return false;
    return true;
}

// The SSE control and status register of the calling thread, and its setting.
inline unsigned int current_csr() {
#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
    return _mm_getcsr();
#else
    return 0;
#endif
}
inline void set_csr(unsigned int csr) {
#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
    _mm_setcsr(csr);
#else
    (void)csr;
#endif
}

// One task on a background thread, joined by join() or on destruction (so that a
// return on an error path waits for it). start() returns false when no thread can be
// started; the task must not throw. The thread is one of the pools of this extension
// (tenex_threads counts its start and its join). The task follows the stop of the call of
// the starting thread (host_loops.h): while the starting thread waits for it in join(), it
// polls the signals of the interpreter, so that a stop reaches the task, whose loops and
// index builds then end.
class BackgroundTask {
public:
    BackgroundTask() = default;
    BackgroundTask(const BackgroundTask&) = delete;
    BackgroundTask& operator=(const BackgroundTask&) = delete;
    ~BackgroundTask() { join(); }
    template <class Task>
    bool start(Task task) {
        try {
            done_ = std::make_shared<Done>();
            auto run = [scope = StopScope::current(), done = done_, task = std::move(task)]() mutable {
                const StopScope::Follow follow(scope);
                task();
                const std::lock_guard<std::mutex> lock(done->mutex);
                done->finished = true;
                done->ended.notify_all();
            };
            tenex_threads::start(thread_, std::move(run));
            return true;
        } catch (...) {
            return false;
        }
    }
    void join() {
        if (thread_.empty()) return;
        StopScope* scope = StopScope::current();
        if (done_ != nullptr && scope != nullptr && scope->on_caller()) {
            std::unique_lock<std::mutex> lock(done_->mutex);
            while (!done_->finished) {
                if (done_->ended.wait_for(lock, std::chrono::milliseconds(50)) == std::cv_status::timeout) {
                    lock.unlock();
                    scope->poll();
                    lock.lock();
                }
            }
        }
        tenex_threads::join_all(thread_);
    }

private:
    struct Done {
        std::mutex mutex;
        std::condition_variable ended;
        bool finished = false;
    };
    std::vector<std::thread> thread_;   // (one at most)
    std::shared_ptr<Done> done_;
};

// Status::unsupported with the reason in diagnostics->message (when diagnostics is given).
Status unsupported(Diagnostics* diagnostics, std::string message) {
    if (diagnostics) diagnostics->message = std::move(message);
    return Status::unsupported;
}

// Simple undirected graph helpers on vertex indices.
// Adjacency lists of the graph whose edges are the pairs with a non-zero entry in either
// triangle of A (K x K, column-major), diagonal ignored; lists sorted, without repeats.
std::vector<std::vector<int64_t>> adjacency_lists(const double* A, int64_t K) {
    std::vector<std::vector<int64_t>> adj(static_cast<size_t>(K));
    for (int64_t j = 0; j < K; ++j)
        for (int64_t i = 0; i < K; ++i)
            if (i != j && A[i + j * K] != 0.0) { adj[i].push_back(j); adj[j].push_back(i); }
    for (auto& a : adj) { std::sort(a.begin(), a.end()); a.erase(std::unique(a.begin(), a.end()), a.end()); }
    return adj;
}

bool has_neighbor(const std::vector<std::vector<int64_t>>& adj, int64_t a, int64_t b) {
    return std::binary_search(adj[a].begin(), adj[a].end(), b);
}

std::vector<int64_t> bfs_distances(const std::vector<std::vector<int64_t>>& adj, int64_t s) {
    std::vector<int64_t> d(adj.size(), -1);
    std::vector<int64_t> q{s};
    d[s] = 0;
    for (size_t h = 0; h < q.size(); ++h)
        for (int64_t w : adj[q[h]])
            if (d[w] < 0) { d[w] = d[q[h]] + 1; q.push_back(w); }
    return d;
}

std::vector<int64_t> bfs_path(const std::vector<std::vector<int64_t>>& adj, int64_t s, int64_t t) {
    std::vector<int64_t> parent(adj.size(), -2);
    std::vector<int64_t> q{s};
    parent[s] = -1;
    for (size_t h = 0; h < q.size() && parent[t] == -2; ++h)
        for (int64_t w : adj[q[h]])
            if (parent[w] == -2) { parent[w] = q[h]; q.push_back(w); }
    std::vector<int64_t> path;
    if (parent[t] == -2) return path;
    for (int64_t v = t; v != -1; v = parent[v]) path.push_back(v);
    std::reverse(path.begin(), path.end());
    return path;
}

// Breadth-first eccentricity of s inside the vertex set (in_set); returns the farthest
// vertex and its distance.
std::pair<int64_t,int64_t> farthest(const std::vector<std::vector<int64_t>>& adj, int64_t s,
                                    const std::vector<char>& in_set, std::vector<int64_t>& d) {
    std::vector<int64_t> q{s};
    d[s] = 0;
    int64_t far = s, best = 0;
    for (size_t h = 0; h < q.size(); ++h)
        for (int64_t w : adj[q[h]])
            if (in_set[w] && d[w] < 0) {
                d[w] = d[q[h]] + 1;
                if (d[w] > best) { best = d[w]; far = w; }
                q.push_back(w);
            }
    for (int64_t v : q) d[v] = -1;
    return {far, best};
}

// Diameter (largest finite breadth-first eccentricity) of the subgraph induced by the
// connected vertex set verts: two breadth-first searches when it is a tree (exact for
// trees), all sources otherwise.
int64_t diameter_of(const std::vector<std::vector<int64_t>>& adj, const std::vector<int64_t>& verts,
                    const std::vector<char>& in_set) {
    if (verts.empty()) return 0;
    int64_t twice_edges = 0;
    for (int64_t v : verts)
        for (int64_t w : adj[v]) twice_edges += in_set[w] ? 1 : 0;
    std::vector<int64_t> d(adj.size(), -1);
    if (twice_edges == 2 * (static_cast<int64_t>(verts.size()) - 1)) {
        const int64_t u = farthest(adj, verts[0], in_set, d).first;
        return farthest(adj, u, in_set, d).second;
    }
    int64_t best = 0;
    for (int64_t s0 : verts) best = std::max(best, farthest(adj, s0, in_set, d).second);
    return best;
}

// Diameter of a whole graph (largest over its components).
int64_t graph_diameter(const std::vector<std::vector<int64_t>>& adj) {
    const int64_t K = static_cast<int64_t>(adj.size());
    std::vector<char> seen(static_cast<size_t>(K), 0);
    int64_t best = 0;
    for (int64_t s0 = 0; s0 < K; ++s0) {
        if (seen[s0]) continue;
        std::vector<int64_t> verts{s0};
        seen[s0] = 1;
        for (size_t h = 0; h < verts.size(); ++h)
            for (int64_t w : adj[verts[h]])
                if (!seen[w]) { seen[w] = 1; verts.push_back(w); }
        std::vector<char> in_set(static_cast<size_t>(K), 0);
        for (int64_t v : verts) in_set[v] = 1;
        best = std::max(best, diameter_of(adj, verts, in_set));
    }
    return best;
}

// Largest edge weight of a minimum spanning forest of the complete graph on the K points
// of Y (d x K) with Euclidean distance weights, zero distances meaning "no edge" (as in the
// weighted adjacency graph that Monocle 3 builds). The largest weight is the same for
// every minimum spanning forest.
// Returns -inf when there is no edge (the maximum of an empty set).
double mst_max_weight(const double* Y, int64_t d, int64_t K) {
    std::vector<char> in(static_cast<size_t>(K), 0);
    std::vector<double> key(static_cast<size_t>(K), kInf);
    double best = -kInf;
    for (int64_t root = 0; root < K; ++root) {
        if (in[root]) continue;
        key[root] = 0.0;
        // Prim on the component of root (dense).
        while (true) {
            int64_t v = -1;
            double kv = kInf;
            for (int64_t i = 0; i < K; ++i)
                if (!in[i] && key[i] < kv) { kv = key[i]; v = i; }
            if (v < 0) break;
            in[v] = 1;
            if (v != root || kv != 0.0) {
                if (kv > best) best = kv;
            }
            for (int64_t i = 0; i < K; ++i) {
                if (in[i]) continue;
                const double w = euclidean_distance_strided(Y + v * d, 1, Y + i * d, 1, d);
                if (w != 0.0 && w < key[i]) key[i] = w;
            }
        }
    }
    return best;
}

}  // namespace

std::string cell_name(int64_t i) { return "c" + std::to_string(i); }

TipConnections select_tip_connections(const std::vector<double>& q, int64_t km,
                                      const std::vector<char>& tip, double qval) {
    TipConnections r;
    if (km < 0 || static_cast<int64_t>(q.size()) < km * km) return r;
    try {
    const int64_t K = static_cast<int64_t>(tip.size());
    for (int64_t j = 0; j < km; ++j) {
        for (int64_t i = 0; i < km; ++i) {
            const double v = q[i + j * km];
            if (v == 0.0) r.any_zero = true;
            if (!(v < qval)) continue;                     // strict, diagonal included
            if (i < K && tip[i] && j < K && tip[j]) r.pairs.emplace_back(i, j);
        }
    }
    } catch (...) {
        r = TipConnections();
    }
    return r;
}

// --------------------------------------------------------------------------- connect_tips

Status connect_tips_with_graph(const double* C, const double* W, int64_t K,
                               const std::vector<int32_t>& kmeans_cluster,
                               const std::vector<std::pair<int32_t,int32_t>>& connection_edges,
                               int64_t m, const ExactSettings& s,
                               std::vector<double>* loop_tree, Diagnostics* diagnostics) {
    try {
        if (C == nullptr || W == nullptr || loop_tree == nullptr || K < 1 || m < 1)
            return Status::invalid_argument;
        if (static_cast<int64_t>(kmeans_cluster.size()) != m) return Status::invalid_argument;
        const int64_t d = 2;
        // mst_g_old: the tree indicator as an unweighted simple graph (W symmetric, zero
        // diagonal; anything else is outside the supported scope).
        for (int64_t j = 0; j < K; ++j) {
            if (W[j + j * K] != 0.0)
                return unsupported(diagnostics, "connect_tips: the principal tree has a self-loop");
            for (int64_t i = j + 1; i < K; ++i)
                if ((W[i + j * K] != 0.0) != (W[j + i * K] != 0.0))
                    return unsupported(diagnostics, "connect_tips: the principal tree is not symmetric");
        }
        const auto adj = adjacency_lists(W, K);
        std::vector<char> tip(static_cast<size_t>(K), 0);
        for (int64_t v = 0; v < K; ++v) tip[v] = adj[v].size() == 1;

        tnx_traj::ppt::PartitionStats stats;
        Status st = tnx_traj::ppt::compute_partition_stats(m, connection_edges, kmeans_cluster,
                                                         s.partition_qval, &stats, nullptr, s.threads);
        if (st != Status::ok) return st;
        const int64_t km = stats.modules;
        if (static_cast<int64_t>(stats.q.size()) != km * km) return Status::internal_error;
        // Module labels in increasing order must be 1..km (k-means labels of non-empty
        // clusters); otherwise Monocle's index arithmetic is outside the supported scope.
        {
            std::vector<int32_t> lv(kmeans_cluster);
            std::sort(lv.begin(), lv.end());
            lv.erase(std::unique(lv.begin(), lv.end()), lv.end());
            if (static_cast<int64_t>(lv.size()) != km) return Status::internal_error;
            for (int64_t i = 0; i < km; ++i)
                if (lv[i] != i + 1)
                    return unsupported(diagnostics, "connect_tips: the k-means labels of the partition "
                                                    "are not consecutive from 1");
        }
        const TipConnections tc = select_tip_connections(stats.q, km, tip, s.partition_qval);
        const auto& valid = tc.pairs;
        const bool any_zero = tc.any_zero;
        loop_tree->assign(static_cast<size_t>(K * K), 0.0);
        for (int64_t i = 0; i < K; ++i)
            for (int64_t j : adj[i]) (*loop_tree)[i + j * K] = 1.0;
        // PAGA matrix G is non-zero exactly where q == 0; without such an entry, or without a
        // valid tip pair, the original tree is returned.
        if (!any_zero) return Status::ok;
        if (valid.empty()) return Status::ok;
        if (valid.size() == 1) {
            // Monocle 3 1.4.27 stops with an error when exactly one valid tip pair remains;
            // this input is reported as reference_error.
            if (diagnostics)
                diagnostics->message = "close_loop: exactly one pair of tips qualifies for a loop "
                                       "edge, a case Monocle 3 stops on. Rerun with "
                                       "close_loop=False";
            return Status::reference_error;
        }
        const int64_t diameter = graph_diameter(adj);
        const double max_node_dist = mst_max_weight(C, d, K);
        const double geo_limit = s.geodesic_distance_ratio * static_cast<double>(diameter);
        const double euc_limit = s.euclidean_distance_ratio * max_node_dist;
        std::vector<std::vector<int64_t>> dist_cache(static_cast<size_t>(K));
        for (const auto& pr : valid) {
            const int64_t a = pr.first, b = pr.second;
            if (dist_cache[a].empty()) dist_cache[a] = bfs_distances(adj, a);
            const int64_t g = dist_cache[a][b];
            const double gd = g < 0 ? kInf : static_cast<double>(g);
            const double ed = euclidean_distance_strided(C + a * d, 1, C + b * d, 1, d);
            if (gd >= geo_limit && euc_limit > ed) {
                if (a == b)
                    return unsupported(diagnostics, "connect_tips: a loop edge would join a tip to itself");
                (*loop_tree)[a + b * K] += 1.0;
                (*loop_tree)[b + a * K] += 1.0;
            }
        }
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

Status connect_tips(const tnx_traj::ppt::BlasLapack& blas, const double* X, int64_t d, int64_t m,
                    const double* C, const double* W, int64_t K,
                    const std::vector<int32_t>& kmeans_cluster, const ExactSettings& s,
                    std::vector<double>* loop_tree, Diagnostics* diagnostics) {
    (void)blas;
    try {
        if (X == nullptr || C == nullptr || W == nullptr || loop_tree == nullptr)
            return Status::invalid_argument;
        if (d != 2) return unsupported(diagnostics, "connect_tips: the coordinates must be two-dimensional");
        if (!all_finite(X, d * m) || !all_finite(C, d * K))
            return unsupported(diagnostics, "connect_tips: the coordinates must be finite");
        std::vector<std::pair<int32_t,int32_t>> edges;
        Status st = connection_graph_k(X, d, m, 2 * static_cast<int64_t>(kNTrees) * kMonocleNnK,
                                       kNTrees, kAnnoySeed, &edges, diagnostics);
        if (st != Status::ok) return st;
        return connect_tips_with_graph(C, W, K, kmeans_cluster, edges, m, s, loop_tree, diagnostics);
    } catch (...) {
        return Status::internal_error;
    }
}

// --------------------------------------------------------------------------- prune_tree

Status prune_tree(const double* original_tree, const double* loop_tree, int64_t K,
                  const std::vector<std::string>& names, int64_t minimal_branch_len,
                  std::vector<double>* pruned, std::vector<std::string>* pruned_names) {
    try {
        if (original_tree == nullptr || loop_tree == nullptr || pruned == nullptr ||
            pruned_names == nullptr || K < 1 || static_cast<int64_t>(names.size()) != K)
            return Status::invalid_argument;
        {
            std::vector<std::string> sorted_names(names);
            std::sort(sorted_names.begin(), sorted_names.end());
            if (std::adjacent_find(sorted_names.begin(), sorted_names.end()) != sorted_names.end())
                return Status::invalid_argument;
        }
        if (K < minimal_branch_len) {
            pruned->assign(loop_tree, loop_tree + K * K);
            *pruned_names = names;
            return Status::ok;
        }
        for (int64_t i = 0; i < K; ++i)
            if (original_tree[i + i * K] != 0.0 || loop_tree[i + i * K] != 0.0) return Status::unsupported;
        // Binarised graphs (mode "undirected": an entry in either triangle makes an edge).
        const auto adj0 = adjacency_lists(original_tree, K);
        const auto adj1 = adjacency_lists(loop_tree, K);
        // Added edges: edges of the loop graph absent from the original tree.
        std::vector<std::pair<int64_t,int64_t>> added;
        for (int64_t i = 0; i < K; ++i)
            for (int64_t j : adj1[i])
                if (j > i && !has_neighbor(adj0, i, j)) added.emplace_back(i, j);
        std::vector<std::pair<int64_t,int64_t>> to_remove;
        std::vector<char> keep(static_cast<size_t>(K), 0);
        for (const auto& e : added) {
            const auto dd = bfs_distances(adj0, e.first);
            const double g = dd[e.second] < 0 ? kInf : static_cast<double>(dd[e.second]);
            if (g >= static_cast<double>(minimal_branch_len)) {
                for (int64_t v : bfs_path(adj0, e.first, e.second)) keep[v] = 1;
            } else {
                to_remove.push_back(e);
            }
        }
        // DFS of the original tree from its first leaf (or its first vertex).
        int64_t root = -1;
        for (int64_t v = 0; v < K && root < 0; ++v)
            if (adj0[v].size() + 1 == 2) root = v;
        if (root < 0) root = 0;
        std::vector<int64_t> order, father(static_cast<size_t>(K), -1), pos(static_cast<size_t>(K), -1);
        {
            std::vector<char> seen(static_cast<size_t>(K), 0);
            std::vector<size_t> ptr(static_cast<size_t>(K), 0);
            std::vector<int64_t> stack{root};
            seen[root] = 1;
            pos[root] = 0;
            order.push_back(root);
            while (!stack.empty()) {
                const int64_t v = stack.back();
                while (ptr[v] < adj0[v].size() && seen[adj0[v][ptr[v]]]) ++ptr[v];
                if (ptr[v] == adj0[v].size()) { stack.pop_back(); continue; }
                const int64_t w = adj0[v][ptr[v]];
                seen[w] = 1;
                father[w] = v;
                pos[w] = static_cast<int64_t>(order.size());
                order.push_back(w);
                stack.push_back(w);
            }
        }
        std::vector<char> del(static_cast<size_t>(K), 0);
        std::vector<char> done_parent(static_cast<size_t>(K), 0);
        for (int64_t c : order) {
            const int64_t p = father[c];
            if (p < 0) continue;
            if (adj0[p].size() <= 2) continue;
            if (done_parent[p]) continue;          // the same parent gives the same result
            done_parent[p] = 1;
            std::vector<int64_t> pn(adj0[p]);
            for (int64_t v : pn)
                if (pos[v] < 0) return Status::internal_error;
            std::sort(pn.begin(), pn.end(), [&](int64_t x, int64_t y) { return pos[x] < pos[y]; });
            // Components of the tree after removing every edge at p.
            std::vector<int64_t> comp(static_cast<size_t>(K), -1);
            auto mark = [&](int64_t s0, int64_t label) {
                std::vector<int64_t> q{s0};
                comp[s0] = label;
                for (size_t h = 0; h < q.size(); ++h)
                    for (int64_t w : adj0[q[h]]) {
                        if (q[h] == p || w == p) continue;
                        if (comp[w] < 0) { comp[w] = label; q.push_back(w); }
                    }
                return q;
            };
            for (int side = 1; side <= 2; ++side) {
                const int64_t start = pn[side];
                std::fill(comp.begin(), comp.end(), -1);
                std::vector<int64_t> verts = mark(start, 0);
                std::vector<char> in_set(static_cast<size_t>(K), 0);
                for (int64_t v : verts) in_set[v] = 1;
                const int64_t len = diameter_of(adj0, verts, in_set) + 1;
                if (static_cast<double>(len) < static_cast<double>(minimal_branch_len))
                    for (int64_t v : verts) del[v] = 1;
            }
        }
        std::vector<int64_t> remap(static_cast<size_t>(K), -1);
        int64_t kept = 0;
        pruned_names->clear();
        for (int64_t v = 0; v < K; ++v) {
            if (del[v] && !keep[v]) continue;
            remap[v] = kept++;
            pruned_names->push_back(names[v]);
        }
        std::vector<double> B(static_cast<size_t>(kept * kept), 0.0);
        std::sort(to_remove.begin(), to_remove.end());
        for (int64_t i = 0; i < K; ++i) {
            if (remap[i] < 0) continue;
            for (int64_t j : adj1[i]) {
                if (remap[j] < 0) continue;
                if (std::binary_search(to_remove.begin(), to_remove.end(),
                                       std::make_pair(std::min(i, j), std::max(i, j))))
                    continue;
                B[remap[i] + remap[j] * kept] = 1.0;
            }
        }
        *pruned = std::move(B);
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

// --------------------------------------------------------------------------- projection

Status project_graph_and_order(const double* Y, const NamedGraph& pg, const double* embedding,
                               int64_t cells, const std::vector<int32_t>& partitions,
                               const std::vector<int64_t>& roots,
                               const std::vector<std::string>& names, ExactResult* out,
                               Diagnostics* diagnostics) {
    try {
        const int64_t K = static_cast<int64_t>(pg.vertex_names.size());
        if (Y == nullptr || embedding == nullptr || out == nullptr) return Status::invalid_argument;
        if (K < 1 || cells < 1 || static_cast<int64_t>(partitions.size()) != cells ||
            static_cast<int64_t>(names.size()) != cells)
            return Status::invalid_argument;
        const int64_t d = 2;
        {
            // Cell names must not coincide with principal-point names: the reference looks
            // columns up by name in the joined matrix [P Y] and merges equal names in the projection graph.
            std::unordered_map<std::string, int64_t> pn;
            for (int64_t k = 0; k < K; ++k) pn.emplace(pg.vertex_names[k], k);
            for (const auto& nm : names)
                if (pn.count(nm))
                    return unsupported(diagnostics, "the cell name '" + nm +
                                                    "' equals the name of a principal point");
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
        auto nearest = [&](int64_t i, const std::vector<int64_t>& cand) {
            const double z[2] = {zx[i], zy[i]};
            double best = kInf;
            int64_t arg = -1;
            for (size_t c = 0; c < cand.size(); ++c) {
                const double dd = euclidean_distance_strided(z, 1, Y + cand[c] * d, 1, d);
                if (arg < 0 || dd < best) { best = dd; arg = static_cast<int64_t>(c); }
            }
            return arg;
        };
        // findNearestPointOnMST: one search over every principal point when the number of
        // components differs from the number of data-set partitions; otherwise component i
        // serves the cells whose label equals i, with the component's local index shifted by
        // the vertex counts of the earlier components.
        std::vector<int64_t> closest(static_cast<size_t>(cells), -1);
        if (nlab != ncomp) {
            std::vector<int64_t> all(static_cast<size_t>(K));
            std::iota(all.begin(), all.end(), 0);
            for (int64_t i = 0; i < cells; ++i) closest[i] = nearest(i, all);
        } else {
            for (int64_t c = 0; c < ncomp; ++c)
                if (labels[c] != c + 1)
                    return unsupported(diagnostics, "partition codes must be the consecutive integers "
                                                    "1 to the number of partitions");
            std::vector<int64_t> offset(static_cast<size_t>(ncomp), 0);
            for (int64_t c = 1; c < ncomp; ++c)
                offset[c] = offset[c - 1] + static_cast<int64_t>(comp_vertices[c - 1].size());
            for (int64_t i = 0; i < cells; ++i) {
                const int64_t c = partitions[i] - 1;
                closest[i] = offset[c] + nearest(i, comp_vertices[c]);
            }
        }
        // project2MST: projection on the incident edges of the nearest principal point.
        std::vector<std::vector<int64_t>> adj(static_cast<size_t>(K));
        for (const auto& e : pg.edges) { adj[e.first].push_back(e.second); adj[e.second].push_back(e.first); }
        for (auto& a : adj) { std::sort(a.begin(), a.end()); a.erase(std::unique(a.begin(), a.end()), a.end()); }
        std::vector<double> P(static_cast<size_t>(d * cells));
        std::vector<int64_t> other(static_cast<size_t>(cells));
        for (int64_t i = 0; i < cells; ++i) {
            const double z[2] = {zx[i], zy[i]};
            const int64_t c = closest[i];
            if (adj[c].empty())
                return unsupported(diagnostics, "a principal point without edges is the nearest point "
                                                "of a cell, which cannot be projected");
            const double* A = Y + c * d;
            double best = kInf;
            int64_t arg = -1;
            double bq[2] = {0.0, 0.0};
            for (int64_t nb : adj[c]) {
                const double* B = Y + nb * d;
                const double ab0 = B[0] - A[0], ab1 = B[1] - A[1];
                const double ab2 = extended_sum_of_two(ab0 * ab0, ab1 * ab1);
                double q[2];
                if (ab2 == 0.0) {
                    q[0] = A[0]; q[1] = A[1];
                } else {
                    const double ap0 = z[0] - A[0], ap1 = z[1] - A[1];
                    const double t = extended_sum_of_two(ap0 * ab0, ap1 * ab1) / ab2;
                    if (t < 0.0) { q[0] = A[0]; q[1] = A[1]; }
                    else if (t > 1.0) { q[0] = B[0]; q[1] = B[1]; }
                    else { q[0] = A[0] + t * ab0; q[1] = A[1] + t * ab1; }
                }
                if (std::isnan(q[0]) || std::isnan(q[1])) { q[0] = B[0]; q[1] = B[1]; }
                const double dd = euclidean_distance_strided(z, 1, q, 1, d);
                if (arg < 0 || dd < best) { best = dd; arg = nb; bq[0] = q[0]; bq[1] = q[1]; }
            }
            P[i * d] = bq[0];
            P[i * d + 1] = bq[1];
            other[i] = arg;
        }
        // Partition loop of project2MST (with one component and several labels every cell
        // is treated as partition "1"); the component used for partition label L is the
        // L-th component.
        std::vector<int32_t> plab(partitions);
        if (ncomp == 1 && nlab > 1) std::fill(plab.begin(), plab.end(), 1);
        std::vector<int32_t> loop_labels(plab);
        std::sort(loop_labels.begin(), loop_labels.end());
        loop_labels.erase(std::unique(loop_labels.begin(), loop_labels.end()), loop_labels.end());
        std::vector<std::string> from, to;
        std::vector<double> w;
        from.reserve(static_cast<size_t>(cells + pg.edges.size()));
        to.reserve(from.capacity());
        w.reserve(from.capacity());
        struct Row { int64_t cell; int64_t source, target; std::string group; double dist; };
        for (int32_t L : loop_labels) {
            if (L < 1 || L > ncomp)
                return unsupported(diagnostics, "partition code " + std::to_string(L) +
                                                " exceeds the number of principal graph components");
            std::vector<Row> rows;
            for (int64_t i = 0; i < cells; ++i) {
                if (plab[i] != L) continue;
                std::string na = pg.vertex_names[closest[i]], nb = pg.vertex_names[other[i]];
                int64_t sa = closest[i], sb = other[i];
                if (nb < na) { std::swap(na, nb); std::swap(sa, sb); }
                const double dx = P[i * d] - Y[sa * d], dy = P[i * d + 1] - Y[sa * d + 1];
                rows.push_back(Row{i, sa, sb, na + "_" + nb, std::sqrt(extended_sum_of_two(dx * dx, dy * dy))});
            }
            std::vector<size_t> ord(rows.size());
            std::iota(ord.begin(), ord.end(), 0);
            std::stable_sort(ord.begin(), ord.end(), [&](size_t x, size_t y) {
                const int c = rows[x].group.compare(rows[y].group);
                if (c != 0) return c < 0;
                return rows[x].dist < rows[y].dist;
            });
            const size_t first_row = w.size();
            double minpos = kInf;
            for (size_t r = 0; r < ord.size(); ++r) {
                const Row& row = rows[ord[r]];
                const bool first = r == 0 || rows[ord[r - 1]].group != row.group;
                double a[2], b[2];
                if (first) {
                    a[0] = Y[row.source * d]; a[1] = Y[row.source * d + 1];
                    from.push_back(pg.vertex_names[row.source]);
                } else {
                    const int64_t prev = rows[ord[r - 1]].cell;
                    a[0] = P[prev * d]; a[1] = P[prev * d + 1];
                    from.push_back(names[prev]);
                }
                b[0] = P[row.cell * d]; b[1] = P[row.cell * d + 1];
                to.push_back(names[row.cell]);
                const double sdiff = extended_sum_of_two(a[0] - b[0], a[1] - b[1]);
                const double wt = std::sqrt(sdiff * sdiff);
                if (wt > 0.0 && wt < minpos) minpos = wt;
                w.push_back(wt);
            }
            if (minpos == kInf && diagnostics)
                diagnostics->warnings.push_back(
                    "projected cell graph: no edge of this component has a positive length, so "
                    "the length offset and every edge weight of the component are +Inf");
            for (size_t r = first_row; r < w.size(); ++r) w[r] = w[r] + minpos;
            // Principal edges of component L, weights the Euclidean distances of the points.
            const NamedGraph& cg = comps[L - 1];
            const std::vector<int64_t>& cv = comp_vertices[L - 1];
            for (const auto& e : cg.edges) {
                const int64_t ga = cv[e.first], gb = cv[e.second];
                from.push_back(pg.vertex_names[ga]);
                to.push_back(pg.vertex_names[gb]);
                w.push_back(euclidean_distance_strided(Y + ga * d, 1, Y + gb * d, 1, d));
            }
        }
        out->projected_graph = graph_from_edge_rows(from, to, w);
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
        std::unordered_map<std::string, int64_t> vid;
        const auto& gv = out->projected_graph.vertex_names;
        for (size_t v = 0; v < gv.size(); ++v) vid.emplace(gv[v], static_cast<int64_t>(v));
        std::vector<int64_t> sources;
        for (int64_t k : root_nodes) {
            double best = kInf;
            int64_t arg = -1;
            for (int64_t i = 0; i < cells; ++i) {
                const double z[2] = {zx[i], zy[i]};
                const double dd = euclidean_distance_strided(Y + k * d, 1, z, 1, d);
                if (arg < 0 || dd < best) { best = dd; arg = i; }
            }
            auto it = vid.find(names[arg]);
            if (it == vid.end()) return Status::internal_error;
            sources.push_back(it->second);
        }
        const int64_t V = static_cast<int64_t>(gv.size());
        std::vector<double> dist(static_cast<size_t>(sources.size() * V));
        Status st = distances(out->projected_graph, sources, dist.data());
        if (st != Status::ok) return st;
        out->pseudotime.assign(static_cast<size_t>(cells), kInf);
        for (int64_t i = 0; i < cells; ++i) {
            auto it = vid.find(names[i]);
            if (it == vid.end()) return Status::internal_error;
            double best = kInf;
            for (size_t r = 0; r < sources.size(); ++r) best = std::min(best, dist[r * V + it->second]);
            out->pseudotime[i] = best;
        }
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

namespace {
// Principal graph of one partition: the non-zero pairs of the final tree (upper
// catalog), vertex ids shifted by offset.
void append_tree_edges(const double* T, int64_t K, int64_t offset,
                       std::vector<std::pair<int64_t,int64_t>>* edges) {
    for (int64_t i = 0; i < K; ++i)
        for (int64_t j = i + 1; j < K; ++j)
            if (T[i + j * K] != 0.0 || T[j + i * K] != 0.0) edges->emplace_back(offset + i, offset + j);
}
}  // namespace

Status project_and_order(const double* Y, int64_t K, const double* T,
                         const double* embedding, int64_t cells,
                         const std::vector<int32_t>& partitions,
                         const std::vector<int64_t>& roots, ExactResult* out,
                         Diagnostics* diagnostics) {
    try {
        if (Y == nullptr || T == nullptr || K < 1) return Status::invalid_argument;
        for (int64_t i = 0; i < K; ++i)
            if (T[i + i * K] != 0.0)
                return unsupported(diagnostics, "the principal tree has a self-loop");
        NamedGraph pg;
        for (int64_t k = 0; k < K; ++k) pg.vertex_names.push_back(y_name(k));
        append_tree_edges(T, K, 0, &pg.edges);
        pg = graph_union({pg});
        std::vector<std::string> names;
        for (int64_t i = 0; i < cells; ++i) names.push_back(cell_name(i));
        return project_graph_and_order(Y, pg, embedding, cells, partitions, roots, names, out,
                                       diagnostics);
    } catch (...) {
        return Status::internal_error;
    }
}

// --------------------------------------------------------------------------- run_exact

LouvainAdvanceFn default_louvain_advance() {
#if defined(TNX_TRAJ_WITH_LOUVAIN)
    return &tnx_traj::louvain::advance_state;
#else
    return nullptr;
#endif
}

Status run_exact_with_louvain(const tnx_traj::ppt::BlasLapack& blas, const double* embedding,
                              int64_t cells, const std::vector<int32_t>& clusters,
                              const std::vector<int32_t>& partitions,
                              const std::vector<int64_t>& roots, tnx_traj::reference_rng::RngState* state,
                              const ExactSettings& settings, ExactResult* out,
                              Diagnostics* diagnostics, const std::vector<std::string>* cell_names,
                              LouvainAdvanceFn louvain, bool* state_final) {
    try {
        if (state_final) *state_final = false;
        if (state == nullptr || out == nullptr) return Status::invalid_argument;
        // Every rejection that does not depend on numerical results, before any numerical
        // work (the Louvain draws feed the next partition, so several partitions with
        // close_loop need the hook).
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
        Status scope_status = check_scope(scope, diagnostics);
        if (scope_status != Status::ok) return scope_status;
        *out = ExactResult();
        const int64_t d = 2;
        // Cell names: given (checked above) or "c<i>".
        std::vector<std::string> names;
        if (cell_names) {
            names = *cell_names;
        } else {
            names.reserve(static_cast<size_t>(cells));
            for (int64_t i = 0; i < cells; ++i) names.push_back(cell_name(i));
        }
        // Partitions learned by learn_graph, in increasing label order.
        std::vector<int32_t> plist = settings.use_partition ? partitions
                                                            : std::vector<int32_t>(static_cast<size_t>(cells), 1);
        std::vector<int32_t> labels(plist);
        std::sort(labels.begin(), labels.end());
        labels.erase(std::unique(labels.begin(), labels.end()), labels.end());

        AnnoySettings as;
        as.n_trees = kNTrees;
        as.seed = kAnnoySeed;
        as.search_k = 2 * static_cast<int64_t>(kNTrees) * kMonocleNnK;
        std::vector<double> Yall;
        NamedGraph pg;
        int64_t Ktot = 0;
        out->partitions.reserve(labels.size());
        // The cells of each partition (d x m) and their Annoy index. One self search
        // (same index, seed and search_k) serves the density kNN and the connection graph
        // of close_loop: its first neighbors are those of a search for fewer (see
        // SelfSearch), so both steps get the results of their own searches. The indices
        // draw from Annoy's own seeded generator, not from the Mersenne-Twister stream, so they are
        // built before the partition loop, several at a time; each partition queries its
        // index (and frees it) in its turn, and a build error is reported there.
        std::vector<std::vector<double>> partition_cells(labels.size());
        std::vector<SelfSearchRequest> requests;
        std::vector<int64_t> request_of(labels.size(), -1);
        for (size_t position = 0; position < labels.size(); ++position) {
            int64_t m = 0;
            for (int64_t i = 0; i < cells; ++i)
                if (plist[i] == labels[position]) ++m;
            std::vector<double>& X = partition_cells[position];
            X.resize(static_cast<size_t>(d * m));
            for (int64_t i = 0, j = 0; i < cells; ++i)
                if (plist[i] == labels[position]) {
                    X[j * d] = embedding[i];
                    X[j * d + 1] = embedding[i + cells];
                    ++j;
                }
            const int64_t k_density = density_query_count(m, kMonocleNnK);
            const int64_t k_connect = connection_query_count(m);
            const bool shared_connect = settings.close_loop && k_connect >= 3;
            if (k_density < 1) continue;
            request_of[position] = static_cast<int64_t>(requests.size());
            requests.push_back(SelfSearchRequest{X.data(), d, m,
                                                 shared_connect ? std::max(k_density, k_connect) : k_density,
                                                 as.search_k, as.n_trees, as.seed});
        }
        // The index of the largest partition is built on one background thread (Annoy
        // builds an index on one thread) while the other indices, the earlier partitions
        // and the k-means of that partition run; that partition waits for it before its
        // queries. Every index is built with the same calls on one thread.
        const size_t request_count = requests.size();
        std::vector<SelfSearchIndexPtr> indices(request_count);
        std::vector<Status> built(request_count, Status::internal_error);
        int64_t deferred = -1;
        if (settings.threads > 1 && request_count > 0) {
            size_t largest = 0;
            for (size_t r = 1; r < request_count; ++r)
                if (requests[r].m > requests[largest].m) largest = r;
            deferred = static_cast<int64_t>(largest);
        }
        BackgroundTask background;
        if (deferred >= 0 &&
            !background.start([&requests, &indices, &built, deferred, csr = current_csr()]() {
                // The caller's SSE control register (rounding, flush-to-zero) on this thread.
                set_csr(csr);
                try {
                    std::vector<SelfSearchIndexPtr> one;
                    const std::vector<Status> status = build_self_search_indices(
                        {requests[static_cast<size_t>(deferred)]}, 1, &one);
                    built[static_cast<size_t>(deferred)] = status[0];
                    indices[static_cast<size_t>(deferred)] = std::move(one[0]);
                } catch (...) {
                    built[static_cast<size_t>(deferred)] = Status::internal_error;
                }
            }))
            deferred = -1;
        {
            std::vector<SelfSearchRequest> others;
            std::vector<size_t> slot;
            for (size_t r = 0; r < request_count; ++r)
                if (static_cast<int64_t>(r) != deferred) {
                    others.push_back(requests[r]);
                    slot.push_back(r);
                }
            std::vector<SelfSearchIndexPtr> made;
            const std::vector<Status> status = build_self_search_indices(others, settings.threads, &made);
            for (size_t o = 0; o < slot.size(); ++o) {
                built[slot[o]] = status[o];
                indices[slot[o]] = std::move(made[o]);
            }
        }
        for (size_t position = 0; position < labels.size(); ++position) {
            const int32_t label = labels[position];
            std::vector<int64_t> members;
            for (int64_t i = 0; i < cells; ++i)
                if (plist[i] == label) members.push_back(i);
            const int64_t m = static_cast<int64_t>(members.size());
            const std::vector<double>& X = partition_cells[position];
            // Center count.
            std::vector<int32_t> cl;
            for (int64_t i : members) cl.push_back(clusters[i]);
            std::sort(cl.begin(), cl.end());
            cl.erase(std::unique(cl.begin(), cl.end()), cl.end());
            const int64_t k = tnx_traj::ppt::resolve_center_count(static_cast<int64_t>(cl.size()), m,
                                                                settings.ncenter);
            // Density kNN (Annoy, from the self search above) and the initialization
            // (initialize_partition).
            const bool shared_connect = settings.close_loop && connection_query_count(m) >= 3;
            if (request_of[position] < 0) return Status::unsupported;     // as density_knn
            tnx_traj::kmeans::InitSettings is;
            is.center_count = k;
            is.threads = settings.threads;
            tnx_traj::kmeans::InitResult init;
            // The partition whose index is built in the background runs its k-means
            // before the queries, while the build goes on: the k-means does not use the
            // neighbors, and the index draws from its own generator. Coordinates of at
            // most 2^60 keep the binary32 neighbor distances finite (the rule that
            // initialize_partition checks before its k-means). An error of the neighbor
            // steps still comes first: the diagnostics of the k-means are then dropped.
            const bool kmeans_first = request_of[position] == deferred && coordinates_below(X, 0x1p60);
            Status kmeans_status = Status::ok;
            Diagnostics before_kmeans;
            if (kmeans_first) {
                if (diagnostics) before_kmeans = *diagnostics;
                kmeans_status = tnx_traj::kmeans::kmeans_partition(X.data(), d, m,
                                                                   density_query_count(m, kMonocleNnK) - 1,
                                                                   is, state, &init, diagnostics);
            }
            if (request_of[position] == deferred) background.join();
            Status st = built[static_cast<size_t>(request_of[position])];
            SelfSearch search;
            if (st == Status::ok)
                st = self_search_with_index(*indices[static_cast<size_t>(request_of[position])], settings.threads,
                                            &search);
            indices[static_cast<size_t>(request_of[position])].reset();
            std::vector<double> nn_dist;
            int64_t q = 0;
            if (st == Status::ok) st = density_knn_from_search(search, kMonocleNnK, &nn_dist, &q);
            if (st != Status::ok) {
                if (kmeans_first && diagnostics) *diagnostics = before_kmeans;
                return st;
            }
            if (kmeans_first) {
                if (kmeans_status != Status::ok) return kmeans_status;
                st = tnx_traj::kmeans::medoid_partition(X.data(), d, m, nn_dist.data(), q, is, &init);
            } else {
                st = tnx_traj::kmeans::initialize_partition(X.data(), d, m, nn_dist.data(), q, is, state,
                                                           &init, diagnostics);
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
            // SimplePPT core.
            tnx_traj::ppt::PptParams pp;
            pp.maxiter = settings.maxiter;
            pp.eps = settings.eps;
            pp.gamma = settings.gamma;
            pp.sigma = settings.sigma;
            pp.threads = settings.threads;
            pp.keep_assignment = settings.keep_assignment;
            tnx_traj::ppt::PptResult ppt;
            st = tnx_traj::ppt::simpleppt(blas, X.data(), d, m, pt.C0.data(), K, pp, &ppt, diagnostics);
            if (st != Status::ok) return st;
            pt.C = std::move(ppt.centers);
            pt.W = std::move(ppt.tree_weights);
            pt.P = std::move(ppt.assignment);
            pt.objectives = std::move(ppt.objectives);
            // Loop closure: connection graph, Louvain draws, then the selection.
            const double* tree = pt.W.data();
            if (settings.close_loop) {
                if (!all_finite(pt.C.data(), d * K))
                    return unsupported(diagnostics, "partition " + std::to_string(label) +
                                                    ": the principal points are not finite");
                std::vector<std::pair<int32_t,int32_t>> edges;
                st = shared_connect ? connection_graph_from_search(search, &edges, diagnostics)
                                    : connection_graph_k(X.data(), d, m, as.search_k, as.n_trees, as.seed,
                                                         &edges, diagnostics);
                if (st != Status::ok) return st;
                if (louvain) {
                    st = louvain(m, edges, state, nullptr);
                    if (st != Status::ok) return st;
                }
                st = connect_tips_with_graph(pt.C.data(), pt.W.data(), K, pt.kmeans_cluster, edges, m,
                                             settings, &pt.loop_tree, diagnostics);
                if (st != Status::ok) return st;
                tree = pt.loop_tree.data();
            }
            // Pruning.
            std::vector<int64_t> keep_idx(static_cast<size_t>(K));
            std::iota(keep_idx.begin(), keep_idx.end(), 0);
            int64_t Kf = K;
            if (settings.prune_graph) {
                st = prune_tree(pt.W.data(), tree, K, mnames, settings.minimal_branch_len,
                                &pt.pruned_tree, &pt.pruned_names);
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
        }
        if (state_final) *state_final = !settings.close_loop || louvain != nullptr;
        pg = graph_union({pg});     // union of the partition graphs (disjoint names)
        return project_graph_and_order(Yall.data(), pg, embedding, cells, partitions, roots, names,
                                       out, diagnostics);
    } catch (...) {
        return Status::internal_error;
    }
}

Status run_exact(const tnx_traj::ppt::BlasLapack& blas, const double* embedding, int64_t cells,
                 const std::vector<int32_t>& clusters, const std::vector<int32_t>& partitions,
                 const std::vector<int64_t>& roots, tnx_traj::reference_rng::RngState* state,
                 const ExactSettings& settings, ExactResult* out, Diagnostics* diagnostics,
                 const std::vector<std::string>* cell_names) {
    return run_exact_with_louvain(blas, embedding, cells, clusters, partitions, roots, state,
                                  settings, out, diagnostics, cell_names,
                                  default_louvain_advance(), nullptr);
}

}  // namespace tnx_traj::mgraph
