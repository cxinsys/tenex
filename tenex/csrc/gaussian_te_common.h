// Gaussian transfer entropy: arithmetic shared by the CPU and CUDA paths.
//
// For a target x and a source y, with the conditioning vector z made of the k own
// lags of x and the conditions at the future and the present time,
//   TE(y -> x) = I(x(t + tau); y(t) | z) = -0.5 log2(1 - r^2)   (bits)
// where r is the partial correlation of x(t + tau) and y(t) given z under the
// Gaussian model. The covariance of z is factorized once per target; each source
// then needs one forward substitution.
#pragma once

#include <cmath>
#include <cstdint>

#include "gaussian_te_fixed_math.h"

#if defined(__CUDACC__)
#define GTE_HOST_DEVICE __host__ __device__ __forceinline__
#else
#define GTE_HOST_DEVICE inline
#endif

namespace gaussian_te {

// Own lags of the target: up to 8 held in registers by the CUDA gather, more through shared memory.
constexpr int kMaxHistory = 32;
constexpr int kMaxConditions = 32;
// Conditioning set (history + 2 conditions) of the per-target factorization: 8 lags with 32 conditions, or up to
// 32 lags with fewer conditions (the factorization is held in shared memory, 72^2 float64).
constexpr int kMaxConditioning = 8 + 2 * kMaxConditions;
// Conditioning sets up to this size use the kernels sized for it (history 8 with 8 conditions); larger sets up to
// kMaxConditioning use the same arithmetic in kernels sized for the maximum.
constexpr int kMaxConditioningFast = 24;
// Lags of a source entered jointly as one block (source_lags).
constexpr int kMaxSourceLags = 4;

// The smallest p-value of a pair: 2^-149, the smallest positive float32. A tail below it (or one that float64 cannot
// hold) is stored as this value, a valid p-value above the exact one, so a p-value is never 0, in float64 and in
// float32 outputs alike.
constexpr double kSmallestPValue = 1.401298464324817e-45;
// A variance at or below this share of its reference carries no information. Both comparisons are relative, so
// the result does not depend on the unit of a variable (a positive factor on its values):
//   - variance_or_zero: the variance of a row of samples (a lag of a variable over the samples of a call, read
//     standardized, centered or as given) against its mean square over the samples. At or below the floor the row
//     is constant up to the rounding of its sums, and its variance is taken as exactly zero. Whether a variable is
//     constant within a segment is decided exactly, from its values (segment_sd).
//   - residual_or_zero and the pivots of cholesky_drop: the residual variance of a variable given other variables
//     against its variance. At or below the floor the variable is a linear combination of the others.
// On series standardized within each segment the variances and the mean squares are O(1), so there the floor is
// the value 1e-12 itself.
constexpr double kVarianceFloor = 1e-12;

// The variance of a variable (centered second moment over the samples), or exactly 0 when it is at or below the
// floor relative to the mean square of the variable (its second moment about zero over the same samples).
GTE_HOST_DEVICE double variance_or_zero(double variance, double mean_square) {
    return variance > kVarianceFloor * mean_square ? variance : 0.0;
}

// The standard deviation of a variable within a segment from its variance there and the smallest and the largest of
// its values there: 0 when every value is the same (a constant segment, whatever the constant), or when the variance
// is 0 (no variation that the float64 squares resolve), else sqrt(variance). The values of a constant segment
// standardize to 0.
GTE_HOST_DEVICE double segment_sd(double variance, double lowest, double highest) {
    return (lowest < highest && variance > 0.0) ? sqrt(variance) : 0.0;
}

// The residual variance of a variable given a conditioning set, or exactly 0 when it is at or below the floor
// relative to the variance of the variable. pair_value and block_value take residual variances in this form.
GTE_HOST_DEVICE double residual_or_zero(double residual_variance, double variance) {
    return residual_variance > kVarianceFloor * variance ? residual_variance : 0.0;
}

// In-place Cholesky factorization of the symmetric q x q matrix a (row-major,
// lower triangle used). A pivot at or below the variance floor, relative to the
// variance of its variable, marks a degenerate dimension (for example a variable
// without variation): its column is set to zero and keep[j] = 0, so the dimension
// is left out of the conditioning set. The variance of variable j is scale[j], or
// the diagonal a[j][j] as given when scale is null (a holds the covariance of the
// variables; scale is for a matrix whose diagonal is already a residual variance).
GTE_HOST_DEVICE void cholesky_drop(double* a, int q, int* keep, const double* scale = nullptr) {
    for (int j = 0; j < q; ++j) {
        double d = a[j * q + j];
        const double limit = kVarianceFloor * (scale != nullptr ? scale[j] : d);
        for (int p = 0; p < j; ++p) d -= a[j * q + p] * a[j * q + p];
        if (!(d > limit)) {
            keep[j] = 0;
            for (int i = j; i < q; ++i) a[i * q + j] = 0.0;
            continue;
        }
        keep[j] = 1;
        const double l = sqrt(d);
        a[j * q + j] = l;
        for (int i = j + 1; i < q; ++i) {
            double v = a[i * q + j];
            for (int p = 0; p < j; ++p) v -= a[i * q + p] * a[j * q + p];
            a[i * q + j] = v / l;
        }
    }
}

// Solve l w = b by forward substitution; dropped dimensions get w = 0.
GTE_HOST_DEVICE void forward_solve(const double* l, const int* keep, int q, const double* b, double* w) {
    for (int i = 0; i < q; ++i) {
        if (!keep[i]) {
            w[i] = 0.0;
            continue;
        }
        double v = b[i];
        for (int p = 0; p < i; ++p) v -= l[i * q + p] * w[p];
        w[i] = v / l[i * q + i];
    }
}

// p_value holds the code of the analytic p-value of the pair (gaussian_te_bartlett.h, pair_p_value): 1 for a pair
// without variation (its p-value is 1), else minus the degrees of freedom of the statistic (-1 for one source lag,
// -m for the m lags of a block that are not degenerate). compute() turns the codes into p-values.
struct PairValue {
    double te_bits;
    double partial_correlation;
    double p_value;
};

// The function of the pair values (log1p of the TE) of the C library on the host and of the CUDA math library on the
// device, whose last bits can differ between hosts and CUDA versions: only under the private test hook cpu_math="libm"
// of the CPU path. Every path takes FixedMath (gaussian_te_fixed_math.h) by default, on the host and on the device.
struct LibraryMath {
    GTE_HOST_DEVICE static double log1p(double x) { return ::log1p(x); }
};

// Partial correlation and its Gaussian TE from the residual moments. The residual
// variances are those of residual_or_zero: 0 marks a variable that holds nothing
// beyond the conditioning set, and the pair then gets TE 0 and the code 1 (p-value 1);
// otherwise the code -1 (one degree of freedom). n_samples is not read.
template <class Math = FixedMath>
GTE_HOST_DEVICE PairValue pair_value(double residual_covariance, double residual_variance_target,
                                     double residual_variance_source, double n_samples) {
    PairValue out{0.0, 0.0, 1.0};
    if (!(residual_variance_target > 0.0) || !(residual_variance_source > 0.0)) return out;
    double r = residual_covariance / sqrt(residual_variance_target * residual_variance_source);
    if (r > 1.0) r = 1.0;
    if (r < -1.0) r = -1.0;
    const double one_minus = 1.0 - r * r;
    const double log_term = one_minus > 0.0 ? Math::log1p(-r * r) : -746.0;   // ln of the smallest double
    out.partial_correlation = r;
    out.te_bits = -0.5 * log_term / 0.69314718055994530942;
    out.p_value = -1.0;
    (void)n_samples;
    return out;
}

// TE of a block of l source lags from the residual moments given z: the l x l residual covariance m of the lags
// (row-major, overwritten by its factor), the residual covariances v of the target future with the lags and the
// residual variance of the target future (in the form of residual_or_zero). R^2 = v' m^-1 v /
// residual_variance_target; the TE is -0.5 log2(1 - R^2), the partial correlation output holds R and the code of
// the p-value is minus the number of lags that are not degenerate (1 when there is none or the target has no
// variation). lag_variance holds the variance of each lag (before the conditioning set is removed): the scale of the
// floor of its pivot.
template <class Math = FixedMath>
GTE_HOST_DEVICE PairValue block_value(double* m, const double* v, int l, double residual_variance_target,
                                      double n_samples, const double* lag_variance) {
    PairValue out{0.0, 0.0, 1.0};
    if (!(residual_variance_target > 0.0)) return out;
    int keep[kMaxSourceLags];
    double w[kMaxSourceLags];
    cholesky_drop(m, l, keep, lag_variance);
    forward_solve(m, keep, l, v, w);
    int d = 0;
    double r2 = 0.0;
    for (int i = 0; i < l; ++i) {
        d += keep[i];
        r2 += w[i] * w[i];
    }
    if (d == 0) return out;
    r2 /= residual_variance_target;
    if (r2 > 1.0) r2 = 1.0;
    if (r2 < 0.0) r2 = 0.0;
    const double log_term = r2 < 1.0 ? Math::log1p(-r2) : -746.0;
    out.partial_correlation = sqrt(r2);
    out.te_bits = -0.5 * log_term / 0.69314718055994530942;
    out.p_value = -double(d);
    (void)n_samples;
    return out;
}

}  // namespace gaussian_te
