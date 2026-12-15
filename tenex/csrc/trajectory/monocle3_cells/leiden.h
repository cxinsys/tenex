// Leiden community detection (V. A. Traag, L. Waltman and N. J. van Eck, Sci. Rep. 9, 5233 (2019)) with the
// constant Potts model (CPM) quality, as Monocle 3 1.4.27 cluster_cells runs it with its defaults: an undirected
// multigraph with unit edge weights and unit node sizes, singletons at the start, the fast local moving of nodes
// with a queue (one empty community offered), the refinement by greedy merging of singletons inside each community,
// the aggregation of the refined communities, the levels repeated while they shrink, the whole optimization
// repeated `iterations` times on the same partition, and a Mersenne-Twister generator (MT19937) for the shuffles.
//
// Host only, reentrant, never throws (bad_alloc becomes out_of_memory).
#pragma once

#include <cstdint>
#include <vector>

#include "../common/traj_common.h"

namespace tnx_traj::mcells {

struct LeidenSettings {
    double resolution = 1e-4;
    int64_t iterations = 2;
    uint32_t seed = 42;
};

struct LeidenResult {
    std::vector<int32_t> membership;   // one-based community of every vertex, community 1 the largest
    int64_t communities = 0;
    double quality = 0.0;              // CPM quality of the final partition
    double modularity = 0.0;
};

// edges: E pairs of zero-based vertex ids (an undirected edge each, parallel edges and loops allowed), in edge-id
// order. vertex_count >= 1. A graph without edges -> reference_error (the modularity is not defined).
Status leiden_cpm(int64_t vertex_count, const std::vector<int32_t>& from, const std::vector<int32_t>& to,
                  const LeidenSettings& settings, LeidenResult* out, Diagnostics* diagnostics);

}  // namespace tnx_traj::mcells
