// Pair values of the exact CPU k-nearest-neighbor search, a block of queries
// against a block of points at a time.
//
// The row scan of knn_cpu (pseudotime.cpp) evaluates pair_value_sk
// (pseudotime_common.h) for every query and every point. These kernels give
// the same value for every pair with the same IEEE operations in the same
// order; the vector code only evaluates several independent pairs at once (one
// pair per lane). The pairs whose scikit-learn layout needs another
// accumulation order (the small-matrix kernel and the split accumulators at
// the end of a large last chunk, see sk_middle_term_skylakex) are not covered
// by these kernels: knn_cpu evaluates them with pair_value_sk.
//
// Instruction sets: AVX-512F, AVX2 with FMA and a scalar version, selected at
// run time (the test hook knn_isa = scalar, avx2 or avx512 requests one explicitly; an
// unsupported request is an error). Every version gives the same bits.
// Compile with -ffp-contract=off.
#pragma once

#include <cstdint>

namespace tnx_pt {
namespace knn_block {

// Arithmetic of a pair value (d features, x the query, y the point, xx and yy
// their squared norms):
//   kSkPanels: c = +0; for each K panel [f0, f1) of the scikit-learn dgemm,
//              s = fma chain of x[f] y[f] from +0 over the panel and
//              c = fma(-2, s, c); value = max0((xx + c) + yy)
//   kExact:    s = fma chain over all features; value = max0((xx + (-2 s)) + yy)
//   kTree:     value = sum over f of (x[f] - y[f])^2, added in feature order
// where max0(v) = 0 if v < 0, else v.
enum Kind : int { kSkPanels = 0, kExact = 1, kTree = 2 };

// Queries per call (rows of `xq`).
constexpr int kQueryRows = 4;
// Point columns are processed in groups of this many (the panel width must be
// a multiple of it; padding columns give values that are not used).
constexpr int64_t kPointGroup = 16;

struct BlockArgs {
    int kind;
    int64_t d;                 // features
    const double* xq;          // kQueryRows x d, row-major (unused rows: any finite values)
    const double* xxq;         // kQueryRows squared norms
    const double* panel;       // d x width, feature-major: panel[f * width + p]
    const double* yy;          // width squared norms of the points
    int64_t width;             // multiple of kPointGroup
    const int64_t* panel_ends; // kSkPanels: end feature of each K panel (last = d)
    int64_t n_panels;
    double* out;               // kQueryRows x width, row-major
};

using BlockFn = void (*)(const BlockArgs& args);

// Box lower bounds of the certified search (pseudotime.cpp): see knn_block_impl.h.
using BoxRowsFn = void (*)(int64_t d, int64_t rows, const double* xt, const double* lo, const double* hi,
                           double* out);
using BoxBoxFn = double (*)(int64_t d, const double* lo, const double* hi, const double* qlo, const double* qhi);
using BoxRowsF32Fn = void (*)(int64_t d, int64_t rows, const float* xt, const float* lo, const float* hi, float* out);

// Binary32 pre-scores of the certified search (pseudotime.cpp): for the kQueryRows rows
// xq[r] and the `width` points of the feature-major panel,
//   out[r * width + p] = (xn[r] + yn[p]) - 2 * dot, dot the binary32 sum over f of
//   xq[r][f] * panel[f * width + p] (two chains of fused multiply-adds, even and odd
//   features, then their sum; products and additions in feature order in the scalar
//   version),
// and the candidates of row r, cand[r * width + 0 .. n_cand[r]), in increasing p: the
// points p < count whose pre-score is not finite or not above thr[r]. The vector versions
// stop early: after the first stage_end[s] features they form the partial pre-scores
// (xs[r][s] + ys[s * width + p]) - 2 * (dot so far), with the binary32 squared
// norms over the same features, and drop a vector of points when these are above thr[r]
// for every row and every point p < count (no candidates; its out entries are not
// written). The caller uses stages only when no value can overflow.
struct PrescoreArgs {
    int64_t d;
    const float* xq[kQueryRows];   // the rows, d values each
    const float* xn;      // kQueryRows binary32 squared norms
    const float* panel;   // d x width
    const float* yn;      // width binary32 squared norms
    int64_t width;        // multiple of kPointGroup
    int64_t count;        // points of the panel
    const float* thr;     // kQueryRows thresholds
    float* out;           // kQueryRows x width
    int32_t* cand;        // kQueryRows x width
    int64_t* n_cand;      // kQueryRows
    int64_t n_stages;     // early-exit stages
    const int64_t* stage_end;   // n_stages increasing even feature counts below d
    const float* xs[kQueryRows];   // partial squared norms of the rows, n_stages each
    const float* ys;      // n_stages x width partial squared norms
};
using PrescoreFn = void (*)(const PrescoreArgs& args);

struct KernelTable {
    BlockFn block;
    BoxRowsFn box_rows;
    BoxBoxFn box_box;
    PrescoreFn prescore_f32;
    BoxRowsF32Fn box_rows_f32;
};

enum class Isa : int { scalar = 0, avx2 = 1, avx512 = 2 };

// The kernels of the selected instruction set (first call: detection and the
// the request of the test hook knn_isa).
const KernelTable& kernels();
Isa current_isa();
const char* isa_name(Isa isa);

extern const KernelTable kScalarKernels;
extern const KernelTable kAvx2Kernels;
extern const KernelTable kAvx512Kernels;

}  // namespace knn_block
}  // namespace tnx_pt
