// Host array reductions.
//
// Uses the binary80 arithmetic of curve_ext80.h (adapted from Berkeley SoftFloat 3e,
// BSD-3-Clause; notice retained there). Compile with -ffp-contract=off, no fast-math.
#include "curve_reductions.h"

#include "../common/host_arithmetic.h"
#include "../common/parallel_ranges.h"

#include <algorithm>

namespace tnx_traj::curve {

void cumulative_sum_host(const double* x, int64_t n, double* out) {
    CumsumState state = cumsum_start();
    for (int64_t k = 0; k < n; ++k) out[k] = cumsum_step(state, x[k]);
}

void row_sums_host(const double* m, int64_t rows, int64_t cols, double* out) {
    for (int64_t i = 0; i < rows; ++i) out[i] = line_reduce(m + i * cols, cols, 1, false);
}

void row_means_host(const double* m, int64_t rows, int64_t cols, double* out) {
    for (int64_t i = 0; i < rows; ++i) out[i] = line_reduce(m + i * cols, cols, 1, true);
}

void col_sums_host(const double* m, int64_t rows, int64_t cols, double* out) {
    for (int64_t j = 0; j < cols; ++j) out[j] = line_reduce(m + j, rows, cols, false);
}

void col_means_host(const double* m, int64_t rows, int64_t cols, double* out) {
    for (int64_t j = 0; j < cols; ++j) out[j] = line_reduce(m + j, rows, cols, true);
}

void weighted_column_means_host(const double* m, int64_t rows, int64_t cols, const double* w,
                                double* out) {
    using namespace detail;
    // Kept rows and the sum of their weights (as extended_sum, with its overflow rule).
    Ext80 weight_total = ext80_zero();
    int64_t kept = 0;
    for (int64_t i = 0; i < rows; ++i) {
        if (!weighted_row_kept(w[i])) continue;
        weight_total = ext80_add_m(weight_total, w[i]);
        ++kept;
    }
    if (kept == 0) {
        for (int64_t j = 0; j < cols; ++j) out[j] = double_of(k_default_nan_bits);
        return;
    }
    const double weight_sum = to_double_sum_rule(weight_total);
    // Normalized weight, product, column sum over kept rows in row order. Columns are
    // independent; each column keeps its row order, so the threads do not change bits.
    // Every thread computes in the default floating-point state, on the threads of the host
    // pool (parallel_ranges), in ranges of at least 16,384 products.
    parallel_ranges(cols, host_call_threads(), std::max<int64_t>(1, 16384 / std::max<int64_t>(rows, 1)),
                    [&](int64_t j0, int64_t j1) {
        const HostArithmeticScope arithmetic;
        for (int64_t j = j0; j < j1; ++j) {
            Ext80 total = ext80_zero();
            for (int64_t i = 0; i < rows; ++i) {
                if (!weighted_row_kept(w[i])) continue;
                const double normalized = x86_divide(w[i], weight_sum);
                total = ext80_add_m(total, x86_multiply(m[i * cols + j], normalized));
            }
            out[j] = to_double(total);
        }
    });
}

void group_means_host(const double* values, int64_t dims, const int64_t* starts,
                      const int64_t* counts, int64_t groups, double* out) {
    // Groups are independent; each mean keeps its element order. Every thread computes in
    // the default floating-point state, on the threads of the host pool (parallel_ranges), in
    // ranges of at least 16,384 values.
    int64_t values_count = 0;
    for (int64_t g = 0; g < groups; ++g) values_count += counts[g] * dims;
    const int64_t per_group = std::max<int64_t>(1, values_count / std::max<int64_t>(groups, 1));
    parallel_ranges(groups, host_call_threads(), std::max<int64_t>(1, 16384 / per_group), [&](int64_t g0, int64_t g1) {
        const HostArithmeticScope arithmetic;
        for (int64_t g = g0; g < g1; ++g)
            for (int64_t j = 0; j < dims; ++j)
                out[g * dims + j] = extended_mean(values + starts[g] * dims + j, counts[g], dims);
    });
}

}  // namespace tnx_traj::curve
