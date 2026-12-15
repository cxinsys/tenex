// hypot for the implicit-shift step of the DPT tridiagonal QL/QR iteration.
// pair_length(x, y) returns hypot(x, y) and pair_length_unit(x) returns hypot(x, 1.0) with
// the bits of the C library hypot of the reference platform (glibc 2.39, x86-64), for every
// binary64 input, identically on the host and on CUDA.
// Method: C. F. Borges, "Algorithm 1014: An Improved Algorithm for hypot(x,y)",
// ACM Trans. Math. Softw. 47(1) (2021), doi:10.1145/3428446 (arXiv:1904.09481).
//
// Outline (paper sections 3, 4 and 4.2):
//   1. NaN and infinity rules of the reference, decided on the bit patterns.
//   2. Order the magnitudes, big >= small. If small <= big * 2^-27 the result is big
//      (paper section 3; this also covers small == 0).
//   3. Scale both magnitudes by the same power of two so that big lies in [1, 2). The
//      scaling is exact, so the core sees the significands and the exponent difference
//      only; the results of the reference depend on these alone as well.
//   4. Core: h = sqrt(big^2 + small^2) unfused, then the first-order correction
//      h - (h^2 - big^2 - small^2) / (2h), with the residual h^2 - big^2 - small^2 written
//      in one of two forms depending on whether h <= 2 small (paper section 4.2). The
//      grouping of the terms of the second form is the one that gives the reference bits.
//   5. Undo the scaling with one rounded multiplication, so a subnormal result is the
//      core result rounded once more, and a result beyond the range is +inf.
// Every operation is an IEEE 754 binary64 operation rounded to nearest. There is no fused
// multiply-add: on the device the explicitly rounded intrinsics are used, on the host the
// file must be compiled without contraction (-ffp-contract=off, no fast-math).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#ifndef DPT_HD
#ifdef __CUDACC__
#define DPT_HD __host__ __device__
#else
#define DPT_HD
#endif
#endif

// Defined because the general pair_length below is provided.
#define TNX_DPT_HAVE_PAIR_LENGTH 1

namespace tnx_dpt_dense {

namespace pair_length_detail {

DPT_HD inline std::uint64_t bits_of(double v) {
#ifdef __CUDA_ARCH__
    return static_cast<std::uint64_t>(__double_as_longlong(v));
#else
    std::uint64_t b = 0;
    std::memcpy(&b, &v, sizeof b);
    return b;
#endif
}

DPT_HD inline double double_of(std::uint64_t b) {
#ifdef __CUDA_ARCH__
    return __longlong_as_double(static_cast<long long>(b));
#else
    double v = 0.0;
    std::memcpy(&v, &b, sizeof v);
    return v;
#endif
}

// Single IEEE operations, rounded to nearest. On the device the intrinsics keep each one
// a separate rounding whatever --fmad says.
DPT_HD inline double op_add(double p, double q) {
#ifdef __CUDA_ARCH__
    return __dadd_rn(p, q);
#else
    return p + q;
#endif
}

DPT_HD inline double op_sub(double p, double q) {
#ifdef __CUDA_ARCH__
    return __dsub_rn(p, q);
#else
    return p - q;
#endif
}

DPT_HD inline double op_mul(double p, double q) {
#ifdef __CUDA_ARCH__
    return __dmul_rn(p, q);
#else
    return p * q;
#endif
}

DPT_HD inline double op_div(double p, double q) {
#ifdef __CUDA_ARCH__
    return __ddiv_rn(p, q);
#else
    return p / q;
#endif
}

DPT_HD inline double op_sqrt(double p) {
#ifdef __CUDA_ARCH__
    return __dsqrt_rn(p);
#else
    return sqrt(p);
#endif
}

// 2^k as a normal binary64 number, for -1022 <= k <= 1023.
DPT_HD inline double two_to(int k) {
    return double_of(static_cast<std::uint64_t>(k + 1023) << 52);
}

// floor(log2(v)) for a finite v > 0, subnormal v included.
DPT_HD inline int binary_exponent(double v) {
    const std::uint64_t field = bits_of(v) >> 52;
    if (field != 0) {
        return static_cast<int>(field) - 1023;
    }
    // Subnormal: 2^64 * v is normal and exact.
    const std::uint64_t lifted = bits_of(op_mul(v, 0x1p64)) >> 52;
    return static_cast<int>(lifted) - 1023 - 64;
}

// sqrt(big^2 + small^2) for 1 <= big < 2 and big * 2^-27 < small <= big (no underflow or
// overflow can occur in this range).
DPT_HD inline double corrected_core(double big, double small) {
    const double sum_sq = op_add(op_mul(big, big), op_mul(small, small));
    const double h = op_sqrt(sum_sq);
    // residual = h^2 - big^2 - small^2, evaluated around the operand that is closer to h.
    double residual;
    if (h <= op_mul(2.0, small)) {
        // e = h - small (exact). residual = big (2e - big) + (e - 2 (big - small)) e.
        const double e = op_sub(h, small);
        const double first = op_mul(big, op_sub(op_mul(2.0, e), big));
        const double second = op_mul(op_sub(e, op_mul(2.0, op_sub(big, small))), e);
        residual = op_add(first, second);
    } else {
        // e = h - big (exact). residual = 2e (big - 2 small) + ((4e - small) small + e^2).
        const double e = op_sub(h, big);
        const double lead = op_mul(op_mul(2.0, e), op_sub(big, op_mul(2.0, small)));
        const double cross = op_mul(op_sub(op_mul(4.0, e), small), small);
        const double tail = op_add(cross, op_mul(e, e));
        residual = op_add(lead, tail);
    }
    return op_sub(h, op_div(residual, op_mul(2.0, h)));
}

}  // namespace pair_length_detail

// The bits of the reference hypot(x, y) for every pair of binary64 values.
DPT_HD inline double pair_length(double x, double y) {
    namespace d = pair_length_detail;
    const std::uint64_t magnitude = 0x7fffffffffffffffULL;
    const std::uint64_t infinity = 0x7ff0000000000000ULL;
    const std::uint64_t quiet = 0x0008000000000000ULL;

    const std::uint64_t xb = d::bits_of(x);
    const std::uint64_t yb = d::bits_of(y);
    const std::uint64_t xm = xb & magnitude;
    const std::uint64_t ym = yb & magnitude;

    // NaN and infinity rules of the reference: an infinity beats a quiet NaN but not a
    // signaling one; with two NaNs the first operand supplies the result. A NaN result
    // keeps the sign and payload of its operand and has the quiet bit set.
    if (xm > infinity) {
        const bool x_quiet = (xb & quiet) != 0;
        if (x_quiet && ym == infinity) {
            return d::double_of(infinity);
        }
        return d::double_of(xb | quiet);
    }
    if (ym > infinity) {
        const bool y_quiet = (yb & quiet) != 0;
        if (y_quiet && xm == infinity) {
            return d::double_of(infinity);
        }
        return d::double_of(yb | quiet);
    }
    if (xm == infinity || ym == infinity) {
        return d::double_of(infinity);
    }

    // Finite operands. For non-negative binary64 numbers the bit order is the value order.
    const double big = d::double_of(xm >= ym ? xm : ym);
    const double small = d::double_of(xm >= ym ? ym : xm);

    // Widely separated operands (and small == 0): the larger one is the result. The
    // product is exact or, for small > 2^996, infinite (then the ratio exceeds 2^-27).
    if (d::op_mul(small, 0x1p27) <= big) {
        return big;
    }

    // Exact scaling of both operands by 2^-p, p = floor(log2(big)), in two steps of at most
    // 2^537 each: afterwards big is in [1, 2) and small in (2^-27, big].
    const int p = d::binary_exponent(big);
    const int step_one = (-p) / 2;
    const int step_two = (-p) - step_one;
    const double big_n = d::op_mul(d::op_mul(big, d::two_to(step_one)), d::two_to(step_two));
    const double small_n = d::op_mul(d::op_mul(small, d::two_to(step_one)), d::two_to(step_two));

    const double core = d::corrected_core(big_n, small_n);

    // Scale back with a single rounding. For p >= -1022 the factor is normal and the product
    // is exact or overflows to +inf. Below, the first factor keeps the value normal (exact)
    // and the second rounds once to the subnormal grid.
    if (p >= -1022) {
        return d::op_mul(core, d::two_to(p));
    }
    return d::op_mul(d::op_mul(core, d::two_to(p + 600)), d::two_to(-600));
}

// The bits of the reference hypot(x, 1.0) for every binary64 x (the shift norm of
// projected.h).
DPT_HD inline double pair_length_unit(double x) {
    return pair_length(x, 1.0);
}

}  // namespace tnx_dpt_dense
