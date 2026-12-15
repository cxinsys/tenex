// Arithmetic of the tiled approximate SimplePPT core (monocle3_simpleppt_approximate with
// path "tiled"), shared by the host and the CUDA device so that both give the same bits.
// Every operation is a single IEEE binary64 operation in the written order: host files
// compile with -ffp-contract=off, device files with --fmad=false, and exp and log are the
// table functions of trajectory/elementary (identical on the host and the device).
#pragma once

#include <cstdint>
#include <limits>

#include "trajectory/common/traj_common.h"
#include "trajectory/elementary/elementary.h"

namespace tnx_pt::tiled_graph {

// Sums over cells are taken in chunks of this many consecutive cells: each chunk adds its
// terms in cell order from +0, and the total adds the chunk sums in chunk order from +0.
// The tiles of the device passes hold whole chunks, so their size never changes a sum.
constexpr int64_t kChunkCells = 256;

// exp(z) rounds to +0 for z < -745.14; soft weights below this bound are +0 and are skipped,
// which leaves every sum unchanged (the sums start at +0 and never become -0).
constexpr double kSoftUnderflow = -746.0;

// Squared Euclidean distance: squared coordinate differences added in coordinate order.
TNX_TRAJ_HD double squared_distance(const double* a, const double* b, int64_t d) {
    double sum = 0.0;
    for (int64_t t = 0; t < d; ++t) {
        const double difference = a[t] - b[t];
        sum = sum + difference * difference;
    }
    return sum;
}

// Unnormalized soft weight exp(-(distance - minimum) / sigma) of a cell and a center.
TNX_TRAJ_HD double soft_weight(double distance, double minimum, double sigma) {
    const double z = -(distance - minimum) / sigma;
    return z < kSoftUnderflow ? 0.0 : tnx_traj::elem::exp_ref(z, false);
}

// Per-cell term of the soft objective: log(normalizer) - minimum / sigma.
TNX_TRAJ_HD double soft_objective_term(double normalizer, double minimum, double sigma) {
    return tnx_traj::elem::log_ref(normalizer, false) - minimum / sigma;
}

// Lower bound for pruning. For axis-aligned boxes A and B (lo/hi per coordinate; a point is a
// box with lo = hi), box_distance_bound returns V with V < squared_distance(a, b, d) for
// every a in A and b in B, or -1 when it gives no bound. Proof, for d <= kBoundMaxDims and
// u = 2^-53: the gap g_t >= 0 of coordinate t is a difference of two binary64 values, whose
// rounding keeps its sign and stays within a factor 1 +- u, so the computed sum
// L' = sum_t fl(g_t^2) satisfies L <= L'(1 + u)^(d+2) + d 2^-1074 for the exact sum L of the
// squared gaps, a lower bound of the exact squared distance s of every pair. squared_distance
// computes s' >= s (1 - u)^(d+2) - d 2^-1074 (one rounding per difference, square and
// addition, all terms >= 0). With L' >= 2^-900 the absolute terms are below 2^-160 L', so
// s' >= L' (1 - 2^-44) for d <= 64, while V = fl(L' (1 - 2^-40)) <= L' (1 - 2^-40)(1 + u)
// < L' (1 - 2^-41). Hence V < s'. (An infinite L' gives no bound.)
constexpr int64_t kBoundMaxDims = 64;
TNX_TRAJ_HD double box_distance_bound(const double* lo_a, const double* hi_a,
                                      const double* lo_b, const double* hi_b, int64_t d) {
    if (d > kBoundMaxDims) return -1.0;
    double sum = 0.0;
    for (int64_t t = 0; t < d; ++t) {
        const double above = lo_b[t] - hi_a[t];
        const double below = lo_a[t] - hi_b[t];
        const double gap = above > 0.0 ? above : (below > 0.0 ? below : 0.0);
        sum = sum + gap * gap;
    }
    return sum >= 0x1p-900 && sum <= 0x1.fffffffffffffp1023 ? sum * (1.0 - 0x1p-40) : -1.0;
}

// Bound of the soft-weight exponent: soft_weight(distance, minimum, sigma) is +0 for every
// distance > V and minimum <= M when fl(V - M) > underflow_gap(sigma). Proof: with
// T = fl(fl(746 sigma)(1 + 2^-40)) >= 746 sigma (1 - u)^2 (1 + 2^-40), fl(V - M) > T gives
// V - M > T / (1 + u) > 746 sigma (1 + 2^-41), so distance - minimum > 746 sigma (1 + 2^-41).
// soft_weight computes t = fl(distance - minimum) >= (distance - minimum)(1 - u) and
// fl(t / sigma) >= (t / sigma)(1 - u) > 746 (1 + 2^-41)(1 - u)^2 > 746, so its exponent
// -fl(t / sigma) is below kSoftUnderflow = -746 and it returns +0 without evaluating exp.
// A sum that skips such terms equals the sum that adds them (the sums skip zero weights).
// For T below 2^-900 (relative bounds fail near the subnormal range) it returns +inf, so no
// term is skipped.
TNX_TRAJ_HD double underflow_gap(double sigma) {
    const double gap = (-kSoftUnderflow * sigma) * (1.0 + 0x1p-40);
    return gap >= 0x1p-900 ? gap : std::numeric_limits<double>::infinity();
}

// soft_weight with gap = underflow_gap(sigma): the same value, without the division and exp
// for the pairs whose difference t = fl(distance - minimum), the t of soft_weight, exceeds
// gap (the proof above with V = distance and M = minimum gives +0 for them).
TNX_TRAJ_HD double soft_weight(double distance, double minimum, double sigma, double gap) {
    const double t = distance - minimum;
    if (t > gap) return 0.0;
    const double z = -t / sigma;
    return z < kSoftUnderflow ? 0.0 : tnx_traj::elem::exp_ref(z, false);
}

// Projection of a cell x onto the edge from a to a + ab (len2 = squared length of ab):
// the fraction t of the closest point, clamped to [0, 1] (0 for an edge of length zero),
// and the squared distance to that point.
TNX_TRAJ_HD double edge_projection(const double* x, const double* a, const double* ab,
                                   double len2, int64_t d, double* fraction) {
    double t = 0.0;
    if (len2 > 0.0) {
        double dot = 0.0;
        for (int64_t k = 0; k < d; ++k) dot = dot + (x[k] - a[k]) * ab[k];
        t = dot / len2;
        t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
    }
    double d2 = 0.0;
    for (int64_t k = 0; k < d; ++k) {
        const double residual = x[k] - (a[k] + t * ab[k]);
        d2 = d2 + residual * residual;
    }
    *fraction = t;
    return d2;
}

// Morton key of the first two coordinates of a point (one for d = 1), each quantized to 16
// bits over the box lo..hi. Only the order of the work (threads, groups) depends on it.
TNX_TRAJ_HD unsigned morton_key(const double* p, const double* lo, const double* hi, int64_t d) {
    unsigned q[2] = {0u, 0u};
    for (int64_t t = 0; t < (d < 2 ? d : 2); ++t) {
        const double span = hi[t] - lo[t];
        double v = span > 0.0 ? (p[t] - lo[t]) / span * 65535.0 : 0.0;
        v = v < 0.0 ? 0.0 : (v > 65535.0 ? 65535.0 : v);
        q[t] = static_cast<unsigned>(v);
    }
    unsigned key = 0u;
    for (int bit = 15; bit >= 0; --bit) key = (key << 2) | (((q[0] >> bit) & 1u) << 1) | ((q[1] >> bit) & 1u);
    return key;
}

}  // namespace tnx_pt::tiled_graph
