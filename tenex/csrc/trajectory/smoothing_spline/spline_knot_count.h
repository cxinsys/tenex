// Default number of inner knots of the smoothing spline for nx distinct values, equal to
// the default knot count of the reference (host and CUDA device, header-only).
//
// The count is computed, not looked up. With exact real arithmetic
//   N(n) = n                                            1 <= n <= 49
//   N(n) = floor(50  * 2^((n - 50) / 150))              50 <= n < 200
//   N(n) = floor(100 * 1.4^((n - 200) / 600))           200 <= n < 800
//   N(n) = floor(140 * (10/7)^((n - 800) / 2400))       800 <= n < 3200
//   N(n) = 200 + floor((n - 3200)^(1/5))                3200 <= n <= 2^31 - 1
// (log-linear interpolation between the points (50, 50), (200, 100), (800, 140) and
// (3200, 200)), except at the anchors n = 50 and n = 200, where the exact value is an
// integer (50, 100) and the count is one lower (49, 99). At n = 800 and n = 3200 the
// count is the exact integer (140, 200). The anchors are handled by rule, not by a
// floating-point evaluation.
//
// Away from the anchors the exact middle-segment value is never closer than 1.77e-4 to an
// integer, so a binary64 evaluation with an absolute error far below that gives
// the exact floor. The evaluation below uses only +, *, / (a Taylor polynomial of the
// exponential on [0, ln 2)), with explicitly rounded intrinsics on the device, so host and
// device produce the same bits. The fifth root is an exact integer root.
#pragma once

#include <cstdint>

#include "../common/traj_common.h"

namespace tnx_traj::spline {

namespace knot_detail {

// Natural logarithms of the three segment ratios 2, 1.4 and 10/7 (binary64 nearest).
constexpr double k_log_2 = 0.6931471805599453094172321;          // 0x1.62e42fefa39efp-1
constexpr double k_log_1_4 = 0.3364722366212129305045934;        // 0x1.588c2d9133490p-2
constexpr double k_log_10_over_7 = 0.3566749439387323789126387;  // 0x1.6d3c324e13f4fp-2
constexpr int64_t k_largest_count_argument = 2147483647;         // 2^31 - 1

TNX_TRAJ_HD double add(double p, double q) {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(p, q);
#else
    return p + q;
#endif
}
TNX_TRAJ_HD double mul(double p, double q) {
#if defined(__CUDA_ARCH__)
    return __dmul_rn(p, q);
#else
    return p * q;
#endif
}
TNX_TRAJ_HD double quo(double p, double q) {
#if defined(__CUDA_ARCH__)
    return __ddiv_rn(p, q);
#else
    return p / q;
#endif
}

// e^z for 0 <= z < 0.7: Taylor polynomial of degree 24 in Horner form,
// 1 + z (1 + z/2 (1 + z/3 (...))). Truncation error below 1e-27; rounding error a few
// units in the last place.
TNX_TRAJ_HD double exp_small(double z) {
    double acc = 1.0;
    for (int k = 24; k >= 1; --k) acc = add(1.0, mul(quo(z, static_cast<double>(k)), acc));
    return acc;
}

// floor(scale * e^(log_ratio * offset / span)) for 0 < offset < span (positive value).
TNX_TRAJ_HD int64_t log_linear_floor(double scale, double log_ratio, int64_t offset, double span) {
    const double z = mul(log_ratio, quo(static_cast<double>(offset), span));
    const double value = mul(scale, exp_small(z));
    return static_cast<int64_t>(value);   // truncation equals floor for positive values
}

// Largest m with m^5 <= r, for 0 <= r < 75^5 (bisection on integers).
TNX_TRAJ_HD int64_t integer_fifth_root(int64_t r) {
    int64_t low = 0;    // low^5 <= r
    int64_t high = 75;  // high^5 > r for every r below 2^31
    while (high - low > 1) {
        const int64_t mid = (low + high) / 2;
        const int64_t power = mid * mid * mid * mid * mid;
        if (power <= r) {
            low = mid;
        } else {
            high = mid;
        }
    }
    return low;
}

}  // namespace knot_detail

// N(nx) above for 1 <= nx <= 2^31 - 1; -1 otherwise (the caller turns -1 into
// unsupported).
TNX_TRAJ_HD int64_t default_inner_knots(int64_t nx) {
    using namespace knot_detail;
    if (nx < 1 || nx > k_largest_count_argument) return -1;
    if (nx < 50) return nx;
    if (nx == 50) return 49;   // anchor: exact value 50
    if (nx < 200) return log_linear_floor(50.0, k_log_2, nx - 50, 150.0);
    if (nx == 200) return 99;  // anchor: exact value 100
    if (nx < 800) return log_linear_floor(100.0, k_log_1_4, nx - 200, 600.0);
    if (nx == 800) return 140; // anchor: exact value 140
    if (nx < 3200) return log_linear_floor(140.0, k_log_10_over_7, nx - 800, 2400.0);
    return 200 + integer_fifth_root(nx - 3200);   // n = 3200 gives 200
}

}  // namespace tnx_traj::spline
