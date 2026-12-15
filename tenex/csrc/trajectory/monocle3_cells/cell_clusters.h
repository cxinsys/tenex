// Monocle 3 1.4.27 cluster_cells with its defaults on the two UMAP coordinates: the Euclidean Annoy index of the
// cells (50 trees, seed 42) searched by every cell for k + 1 neighbors, Monocle's self-first placement, the graph
// of the k neighbors of every cell (n k undirected edges in cell order, unit weights), the Leiden CPM communities
// (leiden.h), and the partitions: the components of the graph of the significant links between communities (an
// upper-tail normal test of the link counts with Holm's adjustment, principal_graph/partition_stats.h).
//
// Host only, reentrant, never throws.
#pragma once

#include <cstdint>
#include <vector>

#include "../common/traj_common.h"
#include "../monocle3_graph/annoy_knn.h"
#include "leiden.h"

namespace tnx_traj::mcells {

struct ClusterSettings {
    int64_t k = 20;
    int32_t n_trees = 50;
    int32_t index_seed = 42;
    int64_t search_k = -1;           // -1: 2 * n_trees * k
    LeidenSettings leiden;           // resolution 1e-4, 2 iterations, seed 42
    double partition_qval = 0.05;
    int64_t threads = 1;
};

struct ClusterResult {
    int64_t k = 0;                         // the neighbor count used (k, or n - 2 when larger)
    std::vector<int32_t> edge_from, edge_to;   // zero-based, n k edges in order
    std::vector<double> knn_dist;          // n x k row-major (the Annoy distances after the self-first rule)
    LeidenResult leiden;
    std::vector<int32_t> clusters;         // one-based (the Leiden membership)
    std::vector<int32_t> partitions;       // one-based
    int64_t partition_count = 0;
    std::vector<double> num_links, qvalues;    // K x K column-major (empty for one cluster)
    double seconds[3] = {0, 0, 0};             // the wall-clock seconds of the graph, the communities, the partitions
};

// The neighbor count, the search_k and the Annoy settings of the graph for n cells (k = n - 2 when larger).
int64_t cluster_neighbors(int64_t n, const ClusterSettings& settings);
int64_t cluster_search_k(int64_t k, const ClusterSettings& settings);
// The neighbor graph from a self search of the Annoy index of the cells with k + 1 neighbors (annoy_knn.h).
Status cluster_graph_from_search(const mgraph::SelfSearch& search, int64_t n, int64_t k, ClusterResult* out,
                                 Diagnostics* diagnostics);
// The neighbor graph of the coordinates (n x 2 row-major).
Status cluster_graph(const double* coords, int64_t n, const ClusterSettings& settings, ClusterResult* out,
                     Diagnostics* diagnostics);
// The communities and the partitions of the graph in `out` (after cluster_graph or with the edges set).
Status cluster_partitions(int64_t n, const ClusterSettings& settings, ClusterResult* out, Diagnostics* diagnostics);
// Both.
Status cluster_cells(const double* coords, int64_t n, const ClusterSettings& settings, ClusterResult* out,
                     Diagnostics* diagnostics);

}  // namespace tnx_traj::mcells
