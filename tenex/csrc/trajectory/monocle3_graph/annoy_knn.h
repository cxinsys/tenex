// kNN steps of the exact Monocle 3 pipeline.
// Uses the upstream Annoy 1.17.3 library (Copyright (c) 2013 Spotify AB, Apache License,
// Version 2.0) from tenex/csrc/third_party/annoy/; the wrapper is TENEX code.
//
// Host only, reentrant, never throws, never prints. The queries of self_search and of
// self_search_with_index run on up to `threads` threads, and build_self_search_indices builds
// the indices of several requests at the same time (one per thread); the rest runs on the
// calling thread.
#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "../common/traj_common.h"

namespace tnx_traj::mgraph {

// Monocle's nearest-neighbor control for its Annoy index (set_nn_control defaults):
// 50 trees, seed 42, search_k = 2 * n_trees * nn_k where nn_k is learn_graph's nn.k
// (25 unless the user gives another value). search_k = -1 selects that default.
struct AnnoySettings { int32_t n_trees = 50; int64_t search_k = -1 /* 2*50*k */; int32_t seed = 42; };

// Density kNN of the initialization. X: d x m (cells are columns).
// nn_k = 0 -> Monocle default 25. Queries min(nn_k, m - 1) neighbors, applies the
// self-first rule and drops the first (self) column.
// out: m x q column-major with q = min(nn_k, m - 1) - 1 (input of initialize_partition).
Status density_knn(const double* X, int64_t d, int64_t m, int64_t nn_k,
                   const AnnoySettings& s, std::vector<double>* out, int64_t* q);

// Connection graph of connect_tips (weight = FALSE). k = min(25, m - 2);
// k + 1 neighbors per cell, self-first rule, self column dropped. Edges are one-based
// (cell i, neighbor j) for i increasing and j in neighbor order (parallel edges kept).
// search_k = -1 selects 2 * n_trees * 25 (learn_graph's nn.k default).
Status connection_graph(const double* X, int64_t d, int64_t m, const AnnoySettings& s,
                        std::vector<std::pair<int32_t,int32_t>>* edges);

// ---- Further entry points (used by the pipeline and the tests) ----

// One Annoy self search of the m cells of X (d x m; index and queries), shared by the
// density kNN and the connection graph of a partition: the index of the cells in row
// order, then the k nearest of every cell in Annoy's order (one-based, no self-first
// rule yet); found[i] neighbors were found for cell i (at most k). The candidates of a
// query do not depend on k, so the first k' <= k of a cell are the k' nearest of a
// search for k'. The queries run on up to `threads` threads (the results do not depend
// on the count); the index is built on the calling thread.
struct SelfSearch {
    int64_t m = 0, k = 0;
    std::vector<int32_t> idx;      // m x k column-major, one-based
    std::vector<double> dist;      // m x k column-major
    std::vector<int32_t> found;    // m
};
Status self_search(const double* X, int64_t d, int64_t m, int64_t k, int64_t search_k,
                   int32_t n_trees, int32_t seed, int64_t threads, SelfSearch* out);
// self_search in two steps: the index of each request (several requests are built at
// the same time, one per thread, largest first), then the queries of one index on up
// to `threads` threads. The status of each request is that of its self_search up to
// the index (argument rules included); X must stay valid until the queries.
struct SelfSearchRequest {
    const double* X; int64_t d, m, k, search_k; int32_t n_trees, seed;
};
struct SelfSearchIndex;
struct SelfSearchIndexDeleter { void operator()(SelfSearchIndex* p) const; };
using SelfSearchIndexPtr = std::unique_ptr<SelfSearchIndex, SelfSearchIndexDeleter>;
std::vector<Status> build_self_search_indices(const std::vector<SelfSearchRequest>& requests,
                                              int64_t threads, std::vector<SelfSearchIndexPtr>* out);
Status self_search_with_index(const SelfSearchIndex& index, int64_t threads, SelfSearch* out);

// The node array of a built index, for a search of the same index elsewhere (the CUDA path): Annoy's
// layout for 32-bit ids, binary32 values and the Euclidean metric, node_bytes bytes per node (the
// descendant count, the offset a, two child ids, the vector; a leaf of at most leaf_capacity items
// keeps their ids from the child ids on), the items first, the roots of the trees in order. The
// view stays valid while the index lives.
struct IndexNodes {
    const unsigned char* nodes = nullptr;
    int64_t node_bytes = 0, node_count = 0, items = 0, leaf_capacity = 0, dimension = 0;
    int64_t k = 0, search_k = 0;      // the query of the request of the index
    const double* X = nullptr;        // the cells of the request (d x m)
    std::vector<int32_t> roots;
};
IndexNodes index_nodes(const SelfSearchIndex& index);
// self_knn for k <= search.k from a self search (the same result, errors included).
Status self_knn_from_search(const SelfSearch& search, int64_t k, std::vector<int32_t>* idx,
                            std::vector<double>* dist, Diagnostics* diagnostics);
// Neighbor counts that density_knn (nn_k as there) and the connection graph query.
int64_t density_query_count(int64_t m, int64_t nn_k);
int64_t connection_query_count(int64_t m);
// density_knn and connection_graph_k from a self search with the same X, n_trees, seed
// and search_k and with search.k at least the count they query (the same results).
Status density_knn_from_search(const SelfSearch& search, int64_t nn_k, std::vector<double>* out,
                               int64_t* q);
Status connection_graph_from_search(const SelfSearch& search,
                                    std::vector<std::pair<int32_t,int32_t>>* edges,
                                    Diagnostics* diagnostics);

// Self search of Monocle's search_nn_matrix + swap_nn_row_index_point: the m cells of X
// (d x m) are the index and the queries; k neighbors per cell (k <= m), search_k as
// given (> 0). idx: m x k column-major, one-based; dist: m x k column-major.
// Returns reference_error when Annoy finds fewer than k neighbors for some row.
Status self_knn(const double* X, int64_t d, int64_t m, int64_t k, int64_t search_k,
                int32_t n_trees, int32_t seed, std::vector<int32_t>* idx,
                std::vector<double>* dist, Diagnostics* diagnostics);

// Connection graph with an explicit search_k for learn_graph's nn.k (search_k > 0).
Status connection_graph_k(const double* X, int64_t d, int64_t m, int64_t search_k,
                          int32_t n_trees, int32_t seed,
                          std::vector<std::pair<int32_t,int32_t>>* edges,
                          Diagnostics* diagnostics);

}  // namespace tnx_traj::mgraph
