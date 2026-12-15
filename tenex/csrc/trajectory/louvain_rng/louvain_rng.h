// Random-number transition of the Louvain clustering that Monocle 3 1.4.27 connect_tips
// calls (resolution 1, unit edge weights): the same sequence of Mersenne-Twister
// uniforms is drawn and the same community labels result. Algorithm: Blondel et al.
// (2008), see louvain_rng.cpp.
//
// Host only. Reentrant, no global state, runs on the calling thread, never throws, never
// prints. Uses the Mersenne-Twister stream tnx_traj::reference_rng::RngState.
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "../common/traj_common.h"
#include "../reference_rng/reference_rng.h"

namespace tnx_traj::louvain {

// Advances *state exactly as the reference Louvain clustering of the connection graph would.
// edges: one-based, parallel edges kept (tnx_traj::mgraph::connection_graph output). Every
// edge has weight 1; a self-loop (i, i) adds 2 to the degree of i, as in the reference.
// Status: invalid_argument for a null state, a negative vertex count or an endpoint
// outside 1..vertex_count; unsupported for vertex_count > 2^24 or more than 2^40
// edges (outside the verified range); otherwise ok. On a status other than ok
// the state is left unchanged. uniforms_consumed (nullable) receives the number of
// uniforms drawn (0 when the status is not ok).
Status advance_state(int64_t vertex_count,
                     const std::vector<std::pair<int32_t, int32_t>>& edges,
                     tnx_traj::reference_rng::RngState* state, int64_t* uniforms_consumed /*nullable*/);

// Whether advance_state accepts a graph of this size (it returns unsupported above 2^24 vertices
// or 2^40 edges): the scope of the draws, also where a caller does not need them.
bool within_scope(int64_t vertex_count, uint64_t edge_count);

// ---- Diagnostics and tests ----

struct Trace {
    // Membership of the original vertices after every aggregation level that changed the
    // partition (zero-based community numbers in order of first appearance), as returned
    // as the memberships of the reference Louvain clustering.
    std::vector<std::vector<int32_t>> memberships;
    // Modularity at the end of each such level (same bits as $modularity of the reference).
    std::vector<double> modularity;
    // Number of local-moving sweeps of each level that was entered (including the level
    // that produced no change).
    std::vector<int64_t> sweeps;
    std::vector<int64_t> level_sizes;   // vertex count of each level entered
};

// As advance_state, and records the level structure in *trace (nullable).
Status advance_state_traced(int64_t vertex_count,
                            const std::vector<std::pair<int32_t, int32_t>>& edges,
                            tnx_traj::reference_rng::RngState* state, int64_t* uniforms_consumed,
                            Trace* trace);

}  // namespace tnx_traj::louvain
