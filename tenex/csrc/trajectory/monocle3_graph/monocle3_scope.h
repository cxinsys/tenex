// Input scope of the exact Monocle 3 path (learn_graph + order_cells).
//
// check_scope decides the rejections of the exact path that its inputs and settings decide
// (those below), and returns the status the path returns for each, with a message. The
// rejections that depend on the principal graph (a cell name equal to the name of a
// principal point, partition codes that are not consecutive from 1 when each partition has
// one component) and the numerical limits arise during the computation. The callers
// check the roots, the generator state and the ranges of the settings. The CPU path
// (run_exact) calls it before any numerical work; any other implementation of the same
// boundary (a device pipeline, a benchmark adapter) can call it first to reject the same
// inputs with the same status and message.
//
// Host only, reentrant, runs on the calling thread, never throws, never prints. It has
// no dependency beyond the common trajectory declarations, so it can be compiled alone.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "../common/traj_common.h"

namespace tnx_traj::mgraph {

// Smallest partition the exact path supports. With learn_graph's default nn.k = 25, the
// density step of a partition of m cells keeps min(25, m - 1) - 1 neighbor distances per
// cell and needs at least two of them, and the loop-closure graph needs min(25, m - 2) >= 2
// neighbors; both hold exactly when m >= 4. On partitions of 1 to 3 cells Monocle 3
// 1.4.27 stops with an error.
constexpr int64_t kMinimumPartitionCells = 4;

struct ScopeInput {
    int64_t cells = 0;
    // 2 * cells coordinates (only their finiteness is checked, so any layout is accepted);
    // nullptr is an invalid argument.
    const double* embedding = nullptr;
    const std::vector<int32_t>* clusters = nullptr;     // one-based, one per cell
    const std::vector<int32_t>* partitions = nullptr;   // one-based, one per cell
    const std::vector<std::string>* cell_names = nullptr;   // nullptr: "c<i>"
    bool use_partition = true;
    bool close_loop = true;
    bool louvain_available = true;   // the Louvain draws of connect_tips are available
    int64_t ncenter = 0;             // 0: Monocle's default node count
    int64_t maxiter = 10;
};

// Returns ok, invalid_argument or unsupported. On a rejection diagnostics->message (when
// diagnostics is not null) states the reason. Checks, in this order:
//   invalid_argument  missing embedding or labels; cells < 1; label counts != cells
//   unsupported       a non-finite coordinate
//   invalid_argument  ncenter < 0 or maxiter < 1
//   invalid_argument  cell_names count != cells
//   unsupported       duplicate, empty or multi-line cell names
//   invalid_argument  a cluster or partition code < 1
//   unsupported       several partitions with close_loop and no Louvain draws
//   unsupported       ncenter == 1 (fewer than two principal points)
//   unsupported       a partition (all cells with use_partition = false) with fewer than
//                     kMinimumPartitionCells cells; the first such partition in increasing
//                     label order is named
Status check_scope(const ScopeInput& input, Diagnostics* diagnostics);

}  // namespace tnx_traj::mgraph
