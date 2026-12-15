// Statistics of Monocle 3 compute_partitions (normal upper tail, Holm adjustment, module
// link counts and significance), with the results of the Monocle 3 1.4.27 reference.
// Host only.
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "../common/traj_common.h"

namespace tnx_traj::ppt {

// P(X > x) for X ~ N(0, s^2) (Cody's rational Chebyshev approximations, ANORM
// evaluation scheme), equal to the reference upper tail.
double normal_upper_tail(double x, double s);

// Holm step-down adjustment of n p-values without NaN, the values of the reference
// (out may alias p).
void step_down_bonferroni(const double* p, int64_t n, double* out);

struct PartitionStats {
    int64_t modules = 0;                 // K: number of distinct membership labels
    std::vector<double> links;           // K x K column-major: (N_ij / T - theta_ij) / T, NaN -> 0
    std::vector<double> q;               // K x K column-major Holm-adjusted p (after NaN -> 0)
    std::vector<std::pair<int32_t,int32_t>> significant;   // one-based (i, j), i != j, q <= threshold,
                                                           // in column-major order (j outer, i inner)
};

// Connection graph as an undirected edge list (one-based vertex ids, parallel edges
// allowed; each edge counts once in both directions, self-loops only reach the zeroed
// diagonal), membership one-based per vertex (k-means labels). Modules are the distinct
// labels in increasing order; module indices in the outputs are their ranks (one-based
// in `significant`). A single module -> reference_error (Monocle 3 stops on this input as
// well); no vertices -> unsupported.
// A thin wrapper of the overload below with diagnostics = nullptr.
Status compute_partition_stats(int64_t vertex_count,
                               const std::vector<std::pair<int32_t,int32_t>>& edges,
                               const std::vector<int32_t>& membership,
                               double q_threshold, PartitionStats* out);
// Same, with the optional diagnostics out-parameter (may be nullptr): on
// reference_error, diagnostics->message states the reason.
Status compute_partition_stats(int64_t vertex_count,
                               const std::vector<std::pair<int32_t,int32_t>>& edges,
                               const std::vector<int32_t>& membership,
                               double q_threshold, PartitionStats* out,
                               Diagnostics* diagnostics);
// Same, with the K x K normal tails on up to `threads` worker threads (the results do
// not depend on it).
Status compute_partition_stats(int64_t vertex_count,
                               const std::vector<std::pair<int32_t,int32_t>>& edges,
                               const std::vector<int32_t>& membership,
                               double q_threshold, PartitionStats* out,
                               Diagnostics* diagnostics, int64_t threads);

}  // namespace tnx_traj::ppt
