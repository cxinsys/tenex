// Soft assignment of SimplePPT (simpleppt.cpp) over the principal points that can get
// a non-zero weight.
//
// A cell n gets the weight exp(-(v(n, k) - min_k v(n, k)) / sigma) on point k, with
// v(n, k) = (|x_n|^2 + |c_k|^2) - 2 x_n^T c_k as the full passes form it. When the
// exponent is below -746 the weight is the +0 that exp returns (simpleppt.cpp checks
// the reference exp once). Here the points are binned on a grid over their first two
// coordinates, and v is formed only for the points of the bins that a certified bound
// does not rule out: a point is left out only if v(n, k) - min_k v(n, k) is provably
// above 746 sigma (1 + 2^-41), so that its weight is exactly +0 and it is not the
// minimum. The bound (see soft_window.cpp) compares the squared distance of the cell
// to a bin, or to the outside of the scanned bins, with the computed minimum over
// points already formed, with relative margins of 2^-40 that cover the rounding of
// v (at most 7.01 2^-53 (|x_n|^2 + |c_k|^2)) and of the bound. The input is the
// two-dimensional UMAP embedding of Monocle 3 (d = 2).
//
// Every value that is formed gets the operations of the full passes: x_n^T c_k is
// the FMA chain of the level-3 product for the rows below dgemm_nn_chain_rows (the
// few rows after it take the product row from dgemm_nn_part), the row sums run over
// increasing k, the column sums of P over increasing n, and the panels of X P are
// one FMA chain each over the non-zero entries in increasing n. The left-out terms are
// +0: they leave the binary80 sums unchanged, and in an FMA chain they could only turn
// a -0 partial sum into +0, which the panel store fma(acc, 1, C) (C never -0) does
// anyway. So every output equals that of the full passes, for every thread count.
#pragma once

#include <cstdint>
#include <vector>

#include "../curve/curve_ext80.h"
#include "matrix_ops.h"

namespace tnx_traj::ppt::window {

// Distances of one cell (x0, x1) with squared norm norm_x to `count` points:
// out[i] = (norm_x + norm_c[i]) - 2 * fma(fma(x1, c1[i], fma(x0, c0[i], +0)), 1, +0).
using DistanceFn = void (*)(double x0, double x1, double norm_x, const double* c0, const double* c1,
                            const double* norm_c, int64_t count, double* out);

// X P over the entries of one column in a row tile (soft_window.cpp): rows (relative
// to r0, increasing) and values p of `count` entries, the K panel starts from the first
// panel of the tile, and the two elements out of that column of X P.
using ProductFn = void (*)(const double* X, int64_t r0, const int32_t* rows, const double* p, int64_t count,
                           const int64_t* panels, double* out);

void distances_avx2(double x0, double x1, double norm_x, const double* c0, const double* c1,
                    const double* norm_c, int64_t count, double* out);
void column_products_avx2(const double* X, int64_t r0, const int32_t* rows, const double* p, int64_t count,
                          const int64_t* panels, double* out);

// The AVX2 forms, or nullptr for the portable loops. Chosen at the first call: the AVX2
// forms when the CPU has AVX2 and FMA. Test hook: simpleppt_isa = scalar or avx2
// requests one (an unavailable request is an error). Every choice gives the same results.
struct Kernels {
    DistanceFn distances = nullptr;
    ProductFn products = nullptr;
};
const Kernels& selected_kernels();

// Test hook simpleppt_window = auto (default) | on | off: auto uses the window for
// partitions with at least kAutoPoints principal points, on for every partition where it
// applies, off never (no output depends on it). Other values throw std::invalid_argument.
// Read at each call.
enum class Mode { automatic, on, off };
Mode requested_mode();
constexpr int64_t kAutoPoints = 256;

struct Inputs {
    const BlasLapack* blas = nullptr;
    const double* X = nullptr;       // d x m, column-major
    const double* x_t = nullptr;     // X^T, m x d
    const double* norm_x = nullptr;  // column sums of X^2
    int64_t d = 0, m = 0, K = 0;
    double sigma = 0.0;
    int64_t threads = 1;
    const std::vector<int64_t>* tile_starts = nullptr;  // row tiles of simpleppt.cpp
};

class SoftAssignment {
public:
    // Whether the window applies to this SimplePPT call (exp_zero: the check of the
    // reference exp in simpleppt.cpp).
    static bool applies(const Inputs& in, bool exp_zero);
    explicit SoftAssignment(const Inputs& in);

    enum class Result { not_applied, ok, non_finite_distance };
    // One soft assignment with the points C (d x K) and norm_c = column sums of C^2: fills
    // min_dist, row_total and log_terms (m), adds the tile column sums of P to col_acc
    // (K binary80 sums, which the caller set to +0), forms X P in XP (d x K) while
    // P stays finite (p_finite), and writes P (m x K) when P is not null. not_applied
    // (nothing written) when a coordinate of C is beyond the range of the bounds: the
    // caller then runs the full passes.
    Result run(const double* C, const double* norm_c, double* P, double* min_dist, double* row_total,
               double* log_terms, curve::Ext80* col_acc, double* XP, bool* p_finite);

private:
    Inputs in_;
    int64_t chain_rows_ = 0;               // rows of X^T C formed as one FMA chain
    std::vector<int64_t> panels_;          // K panel starts of X P (inner dimension m)
    double limit_ = 0.0;                   // 746 sigma (1 + 2^-40)
    Kernels kernels_;
};

}  // namespace tnx_traj::ppt::window
