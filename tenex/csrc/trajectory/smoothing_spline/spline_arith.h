// Slingshot smoothing spline (df = 5).
//
// Explicitly rounded binary64 operations shared by the host and CUDA code. On the
// device every operation maps to a correctly rounded intrinsic, so the CUDA compiler
// can neither contract nor reassociate. On the host the plain operators are used;
// host translation units must be compiled with -ffp-contract=off and without
// fast-math (the .cpp files also set the GCC/Clang contraction pragmas).
#pragma once

#include <cstdint>
#include <cstring>
#include <cmath>

#include "../common/traj_common.h"   // TNX_TRAJ_HD

#if defined(__FAST_MATH__)
#error "the smoothing spline must not be compiled with fast-math"
#endif

namespace tnx_traj {
namespace spline {
namespace detail {

TNX_TRAJ_HD double add_rn(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}

TNX_TRAJ_HD double sub_rn(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dsub_rn(a, b);
#else
    return a - b;
#endif
}

TNX_TRAJ_HD double mul_rn(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}

TNX_TRAJ_HD double div_rn(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}

// One rounding of a*b + c.
TNX_TRAJ_HD double fma_rn(double a, double b, double c) {
#if defined(__CUDA_ARCH__)
    return __fma_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

TNX_TRAJ_HD double sqrt_rn(double a) {
#if defined(__CUDA_ARCH__)
    return __dsqrt_rn(a);
#else
    return std::sqrt(a);
#endif
}

// IEEE roundToIntegralTiesToEven (the default rounding mode is assumed on the host).
TNX_TRAJ_HD double round_ties_even(double a) {
#if defined(__CUDA_ARCH__)
    return rint(a);
#else
    return std::nearbyint(a);
#endif
}

TNX_TRAJ_HD uint64_t to_bits(double d) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint64_t>(__double_as_longlong(d));
#else
    uint64_t u;
    std::memcpy(&u, &d, sizeof u);
    return u;
#endif
}

TNX_TRAJ_HD double from_bits(uint64_t u) {
#if defined(__CUDA_ARCH__)
    return __longlong_as_double(static_cast<long long>(u));
#else
    double d;
    std::memcpy(&d, &u, sizeof d);
    return d;
#endif
}

TNX_TRAJ_HD bool is_finite(double d) {
    return (to_bits(d) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

}  // namespace detail
}  // namespace spline
}  // namespace tnx_traj
