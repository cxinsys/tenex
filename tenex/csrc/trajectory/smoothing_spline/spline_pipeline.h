// Slingshot smoothing spline (df = 5).
//
// Small building blocks shared by the host and CUDA implementations: knot count and
// knot subscripts, penalty contributions of one knot interval, the smoothing parameter
// map lambda(spar) and the df criterion.
#pragma once

#include "spline_arith.h"
#include "spline_bspline.h"
#include "spline_pow16.h"
#include "spline_knot_count.h"
#include "smoothing_spline.h"

namespace tnx_traj {
namespace spline {
namespace detail {

// Pass limit of the smoothing-parameter search (500, the default of the reference).
constexpr int32_t k_search_pass_limit = 500;

// Largest number of distinct x values with a default knot count.
constexpr int64_t k_knot_count_limit = 2147483647;   // 2^31 - 1

// Default inner-knot count N(nx) (spline_knot_count.h). Returns -1 for nx < 1 or
// nx > 2^31 - 1.
TNX_TRAJ_HD int64_t inner_knot_count(int64_t nx) {
    return ::tnx_traj::spline::default_inner_knots(nx);
}

// The largest default inner-knot count (that of nx = 2^31 - 1), used to size workspaces.
TNX_TRAJ_HD int64_t largest_inner_knot_count() {
    return ::tnx_traj::spline::default_inner_knots(k_knot_count_limit);
}

// One-based subscript of the i-th inner knot, i = 0..k-1, by the regular-grid rule
// (k evenly spaced values from 1 to nx) followed by truncation toward zero.
TNX_TRAJ_HD int64_t knot_subscript(int64_t i, int64_t k, int64_t nx) {
    if (k == 1 || i == 0) return 1;
    if (i == k - 1) return nx;
    const double a = 1.0;
    const double b = static_cast<double>(nx);
    const double delta = div_rn(sub_rn(b, a), static_cast<double>(k - 1));
    const double g = add_rn(a, mul_rn(static_cast<double>(i), delta));
    return static_cast<int64_t>(g);  // truncation toward zero (g >= 1)
}

// Untruncated grid value of knot_subscript (a test helper; not used by the fit).
TNX_TRAJ_HD double knot_grid_value(int64_t i, int64_t k, int64_t nx) {
    if (k == 1 || i == 0) return 1.0;
    if (i == k - 1) return static_cast<double>(nx);
    const double delta = div_rn(sub_rn(static_cast<double>(nx), 1.0), static_cast<double>(k - 1));
    return add_rn(1.0, mul_rn(static_cast<double>(i), delta));
}

// Second derivatives of B_{sigma-3} .. B_sigma at both ends of the knot interval
// [t[sigma], t[sigma+1]]. Returns h = t[sigma+1] - t[sigma].
TNX_TRAJ_HD double penalty_interval_derivs(const double* t, int64_t sigma, double left[4], double right[4]) {
    const double h = sub_rn(t[sigma + 1], t[sigma]);
    double tab[4][3];
    bspline_derivatives(t, sigma, t[sigma], tab);
    for (int a = 0; a < 4; ++a) left[a] = tab[a][2];
    bspline_derivatives(t, sigma, t[sigma + 1], tab);
    for (int a = 0; a < 4; ++a) right[a] = tab[a][2];
    return h;
}

// Contribution h * ((P + C) + Q) of the pair (a, e), a <= e, of one interval.
TNX_TRAJ_HD double penalty_pair(double h, const double left[4], const double right[4], int a, int e) {
    const double da = sub_rn(right[a], left[a]);
    const double de = sub_rn(right[e], left[e]);
    const double p = mul_rn(left[a], left[e]);
    const double c = mul_rn(add_rn(mul_rn(da, left[e]), mul_rn(de, left[a])), 0.5);
    const double q = mul_rn(mul_rn(da, de), from_bits(0x3fd54fdf3b645a1dULL));  // 0.3330
    return mul_rn(h, add_rn(add_rn(p, c), q));
}

// Smoothing parameter lambda = ratio * 256^(3 spar - 1), formed as ratio times the power
// of 16 (lambda_pow16) at the binary64 exponent spar * 6 - 2.
TNX_TRAJ_HD double lambda_of_spar(double ratio, double spar) {
    return mul_rn(ratio, lambda_pow16(sub_rn(mul_rn(spar, 6.0), 2.0)));
}

// F = 3 + (target_df - df)^2 (target_df = 5 for Slingshot).
TNX_TRAJ_HD double criterion_of_df(double target_df, double df) {
    const double dd = sub_rn(target_df, df);
    return add_rn(3.0, mul_rn(dd, dd));
}

// Linear extrapolation of the prediction to the right of the data (xi > 1 on the scaled
// axis) from s1 = S(1) and d1 = S'(1): the slope is first rounded as (d1 / rho) * rho,
// then s1 + ((xi - 1) * slope) is returned. Keep this rounding of the slope: using d1
// directly changes some predictions by one unit in the last place.
TNX_TRAJ_HD double extrapolate_right(double s1, double d1, double rho, double xi) {
    const double slope = mul_rn(div_rn(d1, rho), rho);
    return add_rn(s1, mul_rn(sub_rn(xi, 1.0), slope));
}

// Coordinate and span used for the leverage of a pooled point.
TNX_TRAJ_HD void leverage_point(const double* t, int64_t nk, double xbar, double* coord, int64_t* span) {
    if (xbar >= 1.0) {
        *coord = from_bits(0x3feffffffffea028ULL);  // 1 - 1e-11
        *span = nk - 1;
    } else {
        *coord = xbar;
        *span = span_index(t, nk, xbar);
    }
}

// Messages for invalid inputs (status reference_error), in the order in which the
// conditions are tested.
#define SPLINE_MSG_NONFINITE "smoothing spline: x and y must be finite (NaN or infinity found)"
#define SPLINE_MSG_NEGATIVE_WEIGHT "smoothing spline: weights must not be negative"
#define SPLINE_MSG_NAN_WEIGHT "smoothing spline: a weight is NaN"
#define SPLINE_MSG_NO_POSITIVE_WEIGHT "smoothing spline: at least one weight must be positive"
// The pooling tolerance is absolute: x values with the same rounded quotient
// (x - mean) / tolerance count as one value. In Slingshot x is the pseudotime and the
// tolerance is the argument tol.
#define SPLINE_MSG_FEW_UNIQUE \
    "smoothing spline: fewer than four distinct x values after pooling of nearly equal x " \
    "(x values on the same step of the absolute pooling tolerance count as one value. The " \
    "tolerance is the argument tol of slingshot, 1e-4 by default)"
#define SPLINE_MSG_FOREIGN_NONFINITE "smoothing spline: the normalized weights are not finite (weights too large)"
// Messages for inputs outside the supported scope (status unsupported or
// invalid_argument).
#define SPLINE_MSG_GCV_DISABLED "unsupported: fewer distinct x values than target_df (generalized cross-validation not enabled)"
#define SPLINE_MSG_GCV_NO_COLUMN "unsupported: generalized cross-validation needs at least one data column (d >= 1)"
#define SPLINE_MSG_KNOT_COUNT "unsupported: more than 2^31 - 1 distinct x values (no default knot count)"
#define SPLINE_MSG_RATIO "unsupported: non-positive or non-finite trace ratio"
#define SPLINE_MSG_FACTORIZATION "unsupported: banded Cholesky factorization failed during the smoothing-parameter search, so no fit is returned for this input"
#define SPLINE_MSG_CRITERION "unsupported: the smoothing-parameter criterion is not finite or at least 1e100 during the search, so no fit is returned for this input"
#define SPLINE_MSG_INTERVAL "unsupported: evaluation interval outside [4, nk]"
#define SPLINE_MSG_INVALID_ARGUMENT "invalid argument: null pointer, n < 1, d < 0, target_df not finite and > 1, or pooling_tolerance not finite and > 0"

// Argument checks shared by the host and CUDA entry points.
inline bool valid_arguments(const double* lambda, const double* y, const double* w, int64_t n, int64_t d,
                            const double* fitted, const ::tnx_traj::spline::Options& opt) {
    if (lambda == nullptr || w == nullptr || n < 1 || d < 0) return false;
    if (d > 0 && (y == nullptr || fitted == nullptr)) return false;
    if (d > 0 && n > INT64_MAX / d) return false;
    if (!is_finite(opt.target_df) || !(opt.target_df > 1.0)) return false;
    if (!is_finite(opt.pooling_tolerance) || !(opt.pooling_tolerance > 0.0)) return false;
    return true;
}

}  // namespace detail
}  // namespace spline
}  // namespace tnx_traj
