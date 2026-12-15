#pragma once

// A read-only report of the memory plans of the last call of the CUDA path of Monocle 3 on a thread (for the tests
// and the edge gates: whether every step of the call ran in one piece), with the blocks of the spanning-tree steps
// beside the soft assignment, the worker threads of the Annoy builds, the searches of the indices and the tasks
// scheduled beside the partitions. Each step that runs over batches on the
// device records the pieces it took and the rows (cells or queries) that its plan gave a piece; a value holds the
// most pieces, or the least rows of a piece, that any run of the step took in the call, and 0 for a step that did not
// run. The report is reset at the start of every call (monocle3_cuda_native) and read by the binding
// last_monocle3_plan. Recording it changes no plan and no value. Hidden: each shared object keeps its own.
#include <algorithm>
#include <cstdint>

namespace tnx_pt::monocle3_plan {

struct Step {
    int64_t pieces = 0;   // the most pieces of one run of the step in the call (0: the step did not run)
    int64_t rows = 0;     // the least rows that the plan of a run gave a piece (0: the step did not run)
};

struct Report {
    Step annoy_groups;     // the groups of partitions whose Annoy trees are on the device together (rows: partitions)
    Step annoy_search;     // the batches of the queries of a group, a round each (rows: queries)
    Step exact_search;     // the batches of the exact nearest cells (rows: cells)
    Step soft_assign;      // the batches of the cells of a soft assignment of SimplePPT (rows: cells)
    Step kmeans_assign;    // the batches of the points of a k-means assignment (rows: points)
    Step nearest_points;   // the batches of the cells of the projection (rows: cells)
    // The spanning-tree steps of SimplePPT that took a block of their own while the soft assignment held its
    // buffers (the soft assignment plans their bytes with its own, so none should).
    int64_t tree_blocks_beside_soft = 0;
    // The worker threads started for the builds of the Annoy indices beside the calling thread.
    int64_t annoy_build_workers = 0;
    // The searches of Annoy indices on the device, the most indices of one of them, and the partitions searched
    // on the host.
    int64_t annoy_searches[2] = {0, 0};
    int64_t host_searches = 0;
    // The tasks scheduled beside the partitions before their SimplePPT (Louvain draws, k-means of the next
    // partition; on the helper or on the calling thread) and the helper threads started for them.
    int64_t helper_tasks[3] = {0, 0, 0};
};

#if defined(__GNUC__)
__attribute__((visibility("hidden")))
#endif
inline Report& report() {
    thread_local Report state;
    return state;
}

// A run of a step of `rows` rows in pieces of at most `piece` rows.
inline void record(Step& step, int64_t rows, int64_t piece) {
    if (rows <= 0) return;
    piece = std::max<int64_t>(1, std::min(piece, rows));
    step.pieces = std::max(step.pieces, (rows + piece - 1) / piece);
    step.rows = step.rows == 0 ? piece : std::min(step.rows, piece);
}

}  // namespace tnx_pt::monocle3_plan
