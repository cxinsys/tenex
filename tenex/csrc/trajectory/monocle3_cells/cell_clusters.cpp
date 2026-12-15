// Monocle 3 cluster_cells (cell_clusters.h).
#include "cell_clusters.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <new>
#include <string>
#include <utility>

#include "../monocle3_graph/annoy_knn.h"
#include "../principal_graph/partition_stats.h"

namespace tnx_traj::mcells {

int64_t cluster_neighbors(int64_t n, const ClusterSettings& settings) { return std::min(settings.k, n - 2); }

int64_t cluster_search_k(int64_t k, const ClusterSettings& settings) {
    // (search_k from the requested k, not from k + 1)
    (void)k;
    return settings.search_k > 0 ? settings.search_k : 2 * static_cast<int64_t>(settings.n_trees) * settings.k;
}

Status cluster_graph_from_search(const mgraph::SelfSearch& search, int64_t n, int64_t k, ClusterResult* out,
                                 Diagnostics* diagnostics) {
    if (out == nullptr || search.m != n || k < 1) return Status::invalid_argument;
    try {
        std::vector<int32_t> idx;
        std::vector<double> dist;
        const Status st = mgraph::self_knn_from_search(search, k + 1, &idx, &dist, diagnostics);
        if (st != Status::ok) return st;
        out->k = k;
        out->edge_from.resize(static_cast<size_t>(n * k));
        out->edge_to.resize(static_cast<size_t>(n * k));
        out->knn_dist.resize(static_cast<size_t>(n * k));
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < k; ++j) {
                // (column j + 1 of the column-major one-based lists: the self column dropped)
                out->edge_from[static_cast<size_t>(i * k + j)] = static_cast<int32_t>(i);
                out->edge_to[static_cast<size_t>(i * k + j)] = idx[static_cast<size_t>(i + (j + 1) * n)] - 1;
                out->knn_dist[static_cast<size_t>(i * k + j)] = dist[static_cast<size_t>(i + (j + 1) * n)];
            }
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::out_of_memory;
    }
}

Status cluster_graph(const double* coords, int64_t n, const ClusterSettings& settings, ClusterResult* out,
                     Diagnostics* diagnostics) {
    if (coords == nullptr || out == nullptr || settings.k < 1 || settings.n_trees < 1) return Status::invalid_argument;
    if (n < 3) {
        if (diagnostics) diagnostics->message = "cluster_cells needs at least 3 cells";
        return Status::invalid_argument;
    }
    try {
        const int64_t k = cluster_neighbors(n, settings);
        if (k < settings.k && diagnostics)
            diagnostics->warnings.push_back("k is larger than the number of cells minus 2; k = " + std::to_string(k));
        mgraph::SelfSearch search;
        const Status st = mgraph::self_search(coords, 2, n, k + 1, cluster_search_k(k, settings), settings.n_trees,
                                              settings.index_seed, settings.threads, &search);
        if (st != Status::ok) return st;
        return cluster_graph_from_search(search, n, k, out, diagnostics);
    } catch (const std::bad_alloc&) {
        return Status::out_of_memory;
    }
}

Status cluster_partitions(int64_t n, const ClusterSettings& settings, ClusterResult* out, Diagnostics* diagnostics) {
    if (out == nullptr || n < 1) return Status::invalid_argument;
    try {
        auto mark = std::chrono::steady_clock::now();
        Status st = leiden_cpm(n, out->edge_from, out->edge_to, settings.leiden, &out->leiden, diagnostics);
        if (st != Status::ok) return st;
        const auto after_leiden = std::chrono::steady_clock::now();
        out->seconds[1] = std::chrono::duration<double>(after_leiden - mark).count();
        mark = after_leiden;
        struct Finish {
            ClusterResult* out;
            std::chrono::steady_clock::time_point mark;
            ~Finish() { out->seconds[2] = std::chrono::duration<double>(std::chrono::steady_clock::now() - mark).count(); }
        } finish{out, mark};
        out->clusters = out->leiden.membership;
        const int64_t clusters = out->leiden.communities;
        out->num_links.clear();
        out->qvalues.clear();
        if (clusters <= 1) {
            out->partitions.assign(static_cast<size_t>(n), 1);
            out->partition_count = 1;
            return Status::ok;
        }
        std::vector<std::pair<int32_t, int32_t>> edges(out->edge_from.size());
        for (size_t e = 0; e < edges.size(); ++e) edges[e] = {out->edge_from[e] + 1, out->edge_to[e] + 1};
        ppt::PartitionStats stats;
        st = ppt::compute_partition_stats(n, edges, out->clusters, settings.partition_qval, &stats, diagnostics,
                                          settings.threads);
        if (st != Status::ok) return st;
        // the links that stay: significant and not zero; the partitions are the components of their graph,
        // numbered by their smallest cluster
        const int64_t kk = clusters;
        std::vector<int32_t> parent(static_cast<size_t>(kk));
        for (int64_t c = 0; c < kk; ++c) parent[static_cast<size_t>(c)] = static_cast<int32_t>(c);
        auto find = [&](int32_t x) {
            while (parent[static_cast<size_t>(x)] != x) {
                parent[static_cast<size_t>(x)] = parent[static_cast<size_t>(parent[static_cast<size_t>(x)])];
                x = parent[static_cast<size_t>(x)];
            }
            return x;
        };
        for (int64_t b = 0; b < kk; ++b)
            for (int64_t a = 0; a < b; ++a) {
                const size_t at = static_cast<size_t>(a + b * kk);
                if (!(stats.q[at] <= settings.partition_qval) || stats.links[at] == 0.0) continue;
                const int32_t ra = find(static_cast<int32_t>(a)), rb = find(static_cast<int32_t>(b));
                if (ra != rb) parent[static_cast<size_t>(std::max(ra, rb))] = std::min(ra, rb);
            }
        std::vector<int32_t> number(static_cast<size_t>(kk), 0);
        int32_t next = 0;
        for (int64_t c = 0; c < kk; ++c) {
            const int32_t root = find(static_cast<int32_t>(c));
            if (number[static_cast<size_t>(root)] == 0) number[static_cast<size_t>(root)] = ++next;
            number[static_cast<size_t>(c)] = number[static_cast<size_t>(root)];
        }
        out->partition_count = next;
        out->partitions.resize(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i)
            out->partitions[static_cast<size_t>(i)] = number[static_cast<size_t>(out->clusters[static_cast<size_t>(i)] - 1)];
        out->num_links = std::move(stats.links);
        out->qvalues = std::move(stats.q);
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::out_of_memory;
    }
}

Status cluster_cells(const double* coords, int64_t n, const ClusterSettings& settings, ClusterResult* out,
                     Diagnostics* diagnostics) {
    const auto mark = std::chrono::steady_clock::now();
    const Status st = cluster_graph(coords, n, settings, out, diagnostics);
    if (out != nullptr) out->seconds[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - mark).count();
    if (st != Status::ok) return st;
    return cluster_partitions(n, settings, out, diagnostics);
}

}  // namespace tnx_traj::mcells
