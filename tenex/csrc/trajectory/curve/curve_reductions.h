// Extended-precision reductions with the results and NaN rules of the reference
// (sum, cumulative sum, mean, row and column sums and means, weighted column
// means).
//
// The binary80 arithmetic lives in curve_ext80.h (adapted from Berkeley SoftFloat 3e,
// BSD-3-Clause; notice retained there).
#pragma once

#include <cstdint>

#include "../common/traj_common.h"
#include "curve_ext80.h"

namespace tnx_traj::curve {

// Each reduction is written once, as a template over a loop policy that visits
// x[0], x[stride], ..., x[(n-1)*stride] in index order and calls step(i, x[i*stride]).
// The host and the one-thread interface functions use SequentialLoop; the CUDA kernels
// use a policy that prefetches loads into registers (curve_reductions.cu). The order of
// the floating-point operations is the same, so the bits are the same.
namespace detail {

struct SequentialLoop {
    template <typename Step>
    TNX_TRAJ_HD void operator()(const double* x, int64_t n, int64_t stride, Step&& step) const {
        for (int64_t i = 0; i < n; ++i) step(i, x[i * stride]);
    }
};

// Sum (see extended_sum).
template <typename Loop>
TNX_TRAJ_HD double sum_with(const Loop& loop, const double* x, int64_t n, int64_t stride, bool na_rm) {
    Ext80 total = ext80_zero();
    loop(x, n, stride, [&](int64_t, double term) {
        if (!(na_rm && is_nan_bits(bits_of(term)))) total = ext80_add_m(total, term);
    });
    return to_double_sum_rule(total);
}

// Mean (see extended_mean).
template <typename Loop>
TNX_TRAJ_HD double mean_with(const Loop& loop, const double* x, int64_t n, int64_t stride) {
    if (n < 1) return double_of(k_indefinite_bits);
    const Ext80 count = from_count(n);
    Ext80 total = ext80_zero();
    loop(x, n, stride, [&](int64_t, double term) { total = ext80_add_l(total, term); });
    if (is_finite_bits(bits_of(to_double(total)))) {
        // The binary80 total is finite as a binary64 value: first estimate total / n,
        // then add the binary80 mean of the residuals x_i - estimate.
        const Ext80 m0 = divide(total, count);
        const double m0_double = to_double(m0);
        if (!is_finite_bits(bits_of(m0_double))) return m0_double;
        Ext80 residual = ext80_zero();
        loop(x, n, stride, [&](int64_t, double term) {
            residual = add(residual, subtract(from_double(term, true), m0));
        });
        return to_double(add(m0, divide(residual, count)));
    }
    // Otherwise the first estimate is the binary80 sum of the binary64 quotients
    // x_i / n, and the residual correction is accumulated as quotients by n as well.
    const double count_double = static_cast<double>(n);
    Ext80 m0 = ext80_zero();
    loop(x, n, stride, [&](int64_t, double term) { m0 = ext80_add_l(m0, x86_divide(term, count_double)); });
    const double m0_double = to_double(m0);
    if (!is_finite_bits(bits_of(m0_double))) return m0_double;
    Ext80 residual = ext80_zero();
    loop(x, n, stride, [&](int64_t, double term) {
        residual = add(residual, divide(subtract(from_double(term, true), m0), count));
    });
    return to_double(add(m0, residual));
}

// Row and column sums and means: one row or column (n terms, discipline M, no
// overflow rule beyond the ordinary conversion); `mean` divides by n in binary80 first.
template <typename Loop>
TNX_TRAJ_HD double line_with(const Loop& loop, const double* x, int64_t n, int64_t stride, bool mean) {
    Ext80 total = ext80_zero();
    loop(x, n, stride, [&](int64_t, double term) { total = ext80_add_m(total, term); });
    if (mean) total = divide(total, from_count(n));
    return to_double(total);
}

}  // namespace detail

// Sum of x[0], x[stride], ..., x[(n-1)*stride]: binary80 accumulation from +0 in index
// order (discipline M), NaN terms skipped when na_rm, one rounding to binary64; a finite
// total beyond +-DBL_MAX becomes +-infinity. An empty sum is +0. Host and device, one
// thread.
TNX_TRAJ_HD double extended_sum(const double* x, int64_t n, int64_t stride, bool na_rm) {
    return detail::sum_with(detail::SequentialLoop{}, x, n, stride, na_rm);
}

// Mean of x[0], x[stride], ..., x[(n-1)*stride], n >= 1 (discipline L), computed in
// binary80 with one correction pass (mean_with) and rounded once. For n < 1 the x87 real
// indefinite fff8000000000000 is returned, the mean of an empty vector.
TNX_TRAJ_HD double extended_mean(const double* x, int64_t n, int64_t stride) {
    return detail::mean_with(detail::SequentialLoop{}, x, n, stride);
}

// Cumulative sum element: canonical NA if an NA was seen, else canonical NaN if a NaN was
// seen, else the binary64 conversion of the running binary80 sum (discipline M).
struct CumsumState {
    Ext80 total;
    bool seen_na;
    bool seen_nan;
};
TNX_TRAJ_HD CumsumState cumsum_start() { return CumsumState{ext80_zero(), false, false}; }
TNX_TRAJ_HD double cumsum_step(CumsumState& state, double term) {
    const uint64_t bits = detail::bits_of(term);
    if (detail::is_nan_bits(bits)) {
        if (detail::is_missing_nan_bits(bits)) state.seen_na = true;
        else state.seen_nan = true;
    }
    state.total = ext80_add_m(state.total, term);
    if (state.seen_na) return detail::double_of(detail::k_missing_nan_bits);
    if (state.seen_nan) return detail::double_of(detail::k_default_nan_bits);
    return detail::to_double(state.total);
}

// Row or column sum or mean of one line x[0], x[stride], ... (n terms).
TNX_TRAJ_HD double line_reduce(const double* x, int64_t n, int64_t stride, bool mean) {
    return detail::line_with(detail::SequentialLoop{}, x, n, stride, mean);
}

// Weighted column means: a row takes part when its weight is NaN or non-zero.
// Precondition of weighted_column_means_host/_cuda: no weight is negative (-0 is allowed);
// callers reject negative weights first (tnx_pt::bridge::weighted_column_means).
TNX_TRAJ_HD bool weighted_row_kept(double weight) {
    const uint64_t bits = detail::bits_of(weight);
    return detail::is_nan_bits(bits) || (bits << 1) != 0;
}

// ---- Host array functions. Matrices row-major (rows x cols). ----
void cumulative_sum_host(const double* x, int64_t n, double* out);
void row_sums_host(const double* m, int64_t rows, int64_t cols, double* out);
void row_means_host(const double* m, int64_t rows, int64_t cols, double* out);
void col_sums_host(const double* m, int64_t rows, int64_t cols, double* out);
void col_means_host(const double* m, int64_t rows, int64_t cols, double* out);
void weighted_column_means_host(const double* m, int64_t rows, int64_t cols,
                                const double* w, double* out);                      // weighted column means

// Means of contiguous groups: values row-major (total_rows x dims); group g covers rows
// starts[g] .. starts[g]+counts[g]-1. out is (groups x dims) row-major.
void group_means_host(const double* values, int64_t dims, const int64_t* starts,
                      const int64_t* counts, int64_t groups, double* out);

#if defined(TNX_TRAJ_WITH_CUDA)
// Device-pointer versions; identical bits to the host functions. cumulative_sum_cuda and
// extended_sum_cuda run the host functions on one CPU core (8 n bytes of host memory from
// DeviceAllocator::host_allocate when provided) and synchronise the stream; the others are
// device kernels.
Status cumulative_sum_cuda(const double* x, int64_t n, double* out, cudaStream_t stream,
                           const DeviceAllocator& allocator);
Status row_sums_cuda(const double* m, int64_t rows, int64_t cols, double* out,
                     cudaStream_t stream, const DeviceAllocator& allocator);
Status row_means_cuda(const double* m, int64_t rows, int64_t cols, double* out,
                      cudaStream_t stream, const DeviceAllocator& allocator);
Status col_sums_cuda(const double* m, int64_t rows, int64_t cols, double* out,
                     cudaStream_t stream, const DeviceAllocator& allocator);
Status col_means_cuda(const double* m, int64_t rows, int64_t cols, double* out,
                      cudaStream_t stream, const DeviceAllocator& allocator);
Status group_means_cuda(const double* values, int64_t dims, const int64_t* starts,
                        const int64_t* counts, int64_t groups, double* out,
                        cudaStream_t stream, const DeviceAllocator& allocator);
// Scalar results written to device memory (out_device[0]).
Status extended_sum_cuda(const double* x, int64_t n, bool na_rm, double* out_device,
                         cudaStream_t stream, const DeviceAllocator& allocator);
Status extended_mean_cuda(const double* x, int64_t n, double* out_device, cudaStream_t stream,
                          const DeviceAllocator& allocator);
// Device version of weighted_column_means_host.
Status weighted_column_means_cuda(const double* m, int64_t rows, int64_t cols,
                                  const double* w, double* out, cudaStream_t stream,
                                  const DeviceAllocator& allocator);
#endif

}  // namespace tnx_traj::curve
