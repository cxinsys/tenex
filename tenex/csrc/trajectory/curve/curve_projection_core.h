// Arithmetic shared by the host and CUDA projection and ordering (internal header).
//
// Every operation is one explicitly rounded binary64 operation; no fused multiply-add.
#pragma once

#include <cmath>
#include <cstdint>

#include "../common/traj_common.h"
#include "curve_ext80.h"

namespace tnx_traj::curve::detail {

TNX_TRAJ_HD double op_add(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}
TNX_TRAJ_HD double op_sub(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dsub_rn(a, b);
#else
    return a - b;
#endif
}
TNX_TRAJ_HD double op_mul(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
TNX_TRAJ_HD double op_div(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}
TNX_TRAJ_HD double op_sqrt(double a) {
#if defined(__CUDA_ARCH__)
    return __dsqrt_rn(a);
#else
    return std::sqrt(a);
#endif
}

TNX_TRAJ_HD bool finite(double value) { return is_finite_bits(bits_of(value)); }

// Projection step 1 (see project_onto_polyline_host) for coordinate c: the stretched
// first vertex a + stretch * (a - b) and last vertex z + stretch * (z - y). The four
// inputs are read before either output is written, so the outputs may alias the curve.
TNX_TRAJ_HD void stretch_endpoints(const double* curve, int64_t m, int64_t d, int64_t c,
                                 double stretch, double* first, double* last) {
    const double a = curve[c];
    const double b = curve[d + c];
    const double y = curve[(m - 2) * d + c];
    const double z = curve[(m - 1) * d + c];
    *first = op_add(a, op_mul(stretch, op_sub(a, b)));
    *last = op_add(z, op_mul(stretch, op_sub(z, y)));
}

// Projection step 2 for segment k: delta row and squared length (sequential sum from +0).
TNX_TRAJ_HD double segment_setup(const double* s, int64_t d, int64_t k, double* delta_row) {
    double length = 0.0;
    for (int64_t c = 0; c < d; ++c) {
        const double diff = op_sub(s[(k + 1) * d + c], s[k * d + c]);
        delta_row[c] = diff;
        length = op_add(length, op_mul(diff, diff));
    }
    return length;
}

// Projection step 3, one candidate: segment k of positive length (start point, direction and
// squared length). Returns the squared distance of x to the point at the clamped fraction and
// writes that fraction; *finite_out becomes false when the projection numerator or the squared
// distance is not finite. D > 0 fixes the number of coordinates at compile time (the same
// operations in the same order as D = 0 with d = D).
template <int D = 0>
TNX_TRAJ_HD double segment_candidate(const double* x, int64_t d, const double* start,
                                     const double* direction, double segment_length,
                                     double* fraction_out, bool* finite_out) {
    const int64_t count = D > 0 ? D : d;
    double numerator = 0.0;
    for (int64_t c = 0; c < count; ++c)
        numerator = op_add(numerator, op_mul(direction[c], op_sub(x[c], start[c])));
    double fraction = op_div(numerator, segment_length);
    if (fraction < 0.0) fraction = 0.0;
    else if (fraction > 1.0) fraction = 1.0;
    double distance = 0.0;
    for (int64_t c = 0; c < count; ++c) {
        const double coordinate = op_add(start[c], op_mul(fraction, direction[c]));
        const double diff = op_sub(coordinate, x[c]);
        distance = op_add(distance, op_mul(diff, diff));
    }
    if (!finite(numerator) || !finite(distance)) *finite_out = false;
    *fraction_out = fraction;
    return distance;
}

// Projection step 3, result: the projected point q on the chosen segment, its squared distance
// and its position key.
template <int D = 0>
TNX_TRAJ_HD void projection_result(int64_t d, const double* s, const double* delta,
                                   int64_t best_segment, double best_fraction, double best,
                                   double* q, double* distance_out, double* key_out) {
    const int64_t count = D > 0 ? D : d;
    const double* start = s + best_segment * count;
    const double* direction = delta + best_segment * count;
    for (int64_t c = 0; c < count; ++c) q[c] = op_add(start[c], op_mul(best_fraction, direction[c]));
    *distance_out = best;
    *key_out = op_add(op_add(static_cast<double>(best_segment), 0.1), op_mul(0.9, best_fraction));
}

// Projection step 3 for one point. Writes the projected point q, its squared distance and its
// position key. Returns false when an intermediate is not finite or no segment of positive
// length gives a candidate (unsupported, fail closed). The candidates are scanned in segment
// order and the first smallest squared distance wins.
TNX_TRAJ_HD bool project_point(const double* x, int64_t d, const double* s, const double* delta,
                             const double* length, int64_t segments, double* q,
                             double* distance_out, double* key_out) {
    const double positive_infinity = double_of(k_pos_inf_bits);
    double best = positive_infinity;
    int64_t best_segment = -1;
    double best_fraction = 0.0;
    bool all_finite = true;
    for (int64_t k = 0; k < segments; ++k) {
        const double segment_length = length[k];
        if (!(segment_length > 0.0)) continue;
        double fraction;
        const double distance =
            segment_candidate(x, d, s + k * d, delta + k * d, segment_length, &fraction, &all_finite);
        if (distance < best) {
            best = distance;
            best_segment = k;
            best_fraction = fraction;
        }
    }
    if (!all_finite || best_segment < 0) return false;
    projection_result(d, s, delta, best_segment, best_fraction, best, q, distance_out, key_out);
    return true;
}

// Culling of the projection (projection step 3). When every coordinate of x and of the
// stretched curve has magnitude at most M <= k_cull_magnitude_limit, no projection intermediate
// can overflow (|numerator| <= 4 d M^2, squared distance <= 16 d M^2), so every candidate is
// finite. A group of segments whose points all lie in the ball of center c (center of the
// bounding box of their vertices) and radius R (largest computed vertex distance, enlarged by
// cull_radius) can then be skipped for a point x when L = |x - c| (1 - e) - R - e M > 0 and
// L^2 (1 - e) > best, with e = cull_margin(d): every computed squared distance of the group is
// at least L^2 (1 - e) (the factor and the term e M exceed the rounding errors of the bound, of
// the candidate's projected point, which lies within about 8 u sqrt(d) M of the segment, and of
// its squared distance, by a factor of more than 4). Skipped segments are therefore never the
// smallest nor tied with it; the remaining candidates are compared by (squared distance, segment
// index), which selects the same segment as the scan in segment order.
constexpr double k_cull_magnitude_limit = 1e100;

TNX_TRAJ_HD double cull_margin(int64_t d) { return static_cast<double>(d + 16) * 0x1p-48; }

// Radius of a group from its largest computed vertex distance.
TNX_TRAJ_HD double cull_radius(double largest, int64_t d, double magnitude) {
    const double e = cull_margin(d);
    return largest * (1.0 + e) + e * magnitude;
}

// Lower bound L of the distance of x to the points of a group (center, radius).
template <int D = 0>
TNX_TRAJ_HD double cull_lower_bound(const double* x, int64_t d, const double* center, double radius,
                                    double e, double e_magnitude) {
    const int64_t count = D > 0 ? D : d;
    double sum = 0.0;
    for (int64_t c = 0; c < count; ++c) {
        const double diff = x[c] - center[c];
        sum += diff * diff;
    }
#if defined(__CUDA_ARCH__)
    return sqrt(sum) * (1.0 - e) - radius - e_magnitude;
#else
    return std::sqrt(sum) * (1.0 - e) - radius - e_magnitude;
#endif
}

// True when the bound L excludes every candidate of its group for the best so far.
TNX_TRAJ_HD bool cull_excludes(double bound, double e, double best) {
    return bound > 0.0 && bound * bound * (1.0 - e) > best;
}

// Projection step 5: arc-length increment between consecutive projected points.
TNX_TRAJ_HD double arc_increment(const double* current, const double* previous, int64_t d) {
    double total = 0.0;
    for (int64_t c = 0; c < d; ++c) {
        const double diff = op_sub(current[c], previous[c]);
        total = op_add(total, op_mul(diff, diff));
    }
    return op_sqrt(total);
}

// Unsigned sort key for the stable order: ascending (or descending) numeric order with
// -0 == +0, every NaN mapped to the largest key so NaNs stay last; a stable sort on the
// key then gives the permutation, ties in increasing index.
TNX_TRAJ_HD uint64_t order_key(double value, bool decreasing) {
    uint64_t bits = bits_of(value);
    if (is_nan_bits(bits)) return ~UINT64_C(0);
    if ((bits << 1) == 0) bits = 0;
    uint64_t key = (bits >> 63) ? ~bits : (bits | k_integer_bit);
    if (decreasing) key = ~key;  // never the NaN key: non-NaN keys lie in [0x000f..., 0xfff0...]
    return key;
}

}  // namespace tnx_traj::curve::detail
