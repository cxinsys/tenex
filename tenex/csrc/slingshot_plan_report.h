#pragma once

// A read-only report of the memory plans of the last Slingshot call of a thread (for the tests and the edge gates:
// whether every step of the call ran in one piece). Each step that runs over blocks on a device records the pieces it
// took and the rows (entries, pairs or edges) that its plan gave a piece; a value holds the most pieces, or the least
// rows of a piece, that any run of the step took in the call, and 0 for a step that did not run. The report is reset
// at the start of every Slingshot call (slingshot_native_impl) and read by the binding last_slingshot_plan of the
// pseudotime extension. Recording it changes no plan and no value.
//
// The state of a thread lives in one function of each extension (report, defined where the extension defines
// TENEX_SLINGSHOT_PLAN_REPORT_DEFINE), reached through out-of-line functions, as the stage state of
// kernel_stack_stage.h. No header of CUDA or of the tensor library is included.
#include <algorithm>
#include <cstdint>

#if defined(__GNUC__)
#define TENEX_SLINGSHOT_PLAN_HIDDEN __attribute__((visibility("hidden")))
#define TENEX_SLINGSHOT_PLAN_NOINLINE __attribute__((noinline, noipa))  // (no clone)
#else
#define TENEX_SLINGSHOT_PLAN_HIDDEN
#define TENEX_SLINGSHOT_PLAN_NOINLINE
#endif

namespace tnx_pt::slingshot_plan {

// The pieces of a step and the rows of a piece.
struct Step {
    int64_t pieces = 0;   // the most pieces of one run of the step in the call (0: the step did not run)
    int64_t rows = 0;     // the least rows that the plan of a run gave a piece (0: the step did not run)
};

struct Report {
    // The weight updates of the curve stage that ran in blocks (CurveFitter::update_weights_in_blocks, when the
    // n x L matrices of the update at once do not fit), and the losses whose lineage-major copies did not fit (the
    // loss then runs through the lineage-major sum in parts).
    int64_t update_weights_in_blocks = 0;
    int64_t loss_in_parts = 0;
    // The releases of the segments that hold no tensor that the curve stage made on a device (Services::release_cache:
    // before its plan, before the first update makes the second block of the weights and after each update; at most
    // the iterations and two).
    int64_t cache_releases = 0;
    // The row-block steps of a weight update in blocks: the row totals, the weights of cells without weight and the
    // reweighting with the reassignment (rows: cells).
    Step row_totals, zero_weights, reweighting;
    // The lineage-major sum of a matrix in parts of rows (curve_lineage_major_sum; pieces: the parts of one column).
    Step lineage_major_sum;
    // The quantiles of the weight update in pieces of the rank order (curve_ranked_quantiles; rows: entries).
    Step ranked_quantiles;
    // The launches of the cluster pair distances (rows: pairs) and of the gains of the tree edges (rows: edges).
    Step cluster_distances, tree_gains;
};

TENEX_SLINGSHOT_PLAN_HIDDEN Report& report();

// A run of a step of `rows` rows in pieces of at most `piece` rows.
inline void record(Step& step, int64_t rows, int64_t piece) {
    if (rows <= 0) return;
    piece = std::max<int64_t>(1, std::min(piece, rows));
    const int64_t pieces = (rows + piece - 1) / piece;
    step.pieces = std::max(step.pieces, pieces);
    step.rows = step.rows == 0 ? piece : std::min(step.rows, piece);
}

// A run of a step in the given number of pieces, whose plan gave a piece at most `least` rows.
inline void record_pieces(Step& step, int64_t pieces, int64_t least) {
    if (pieces <= 0) return;
    step.pieces = std::max(step.pieces, pieces);
    least = std::max<int64_t>(1, least);
    step.rows = step.rows == 0 ? least : std::min(step.rows, least);
}

#if defined(TENEX_SLINGSHOT_PLAN_REPORT_DEFINE)
TENEX_SLINGSHOT_PLAN_HIDDEN TENEX_SLINGSHOT_PLAN_NOINLINE Report& report() {
    thread_local Report state;
    return state;
}
#endif

}  // namespace tnx_pt::slingshot_plan
