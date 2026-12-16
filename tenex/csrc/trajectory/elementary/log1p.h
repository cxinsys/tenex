/*
 * log1p(x) = log(1 + x) whose results equal bit for bit those of the C math library of the
 * reference platform (libm 2.39, x86-64 Linux), in its two variants (elementary.h):
 *   fused = true   the results on a CPU with fused multiply-add,
 *   fused = false  the results on a CPU without fused multiply-add.
 * Host and CUDA device; header-only.
 *
 * The method and its constants are those of Sun fdlibm s_log1p.c as distributed in FreeBSD msun
 * (lib/msun/src/s_log1p.c, file sha256
 * 90ff756e157351116a423e1820ecfad0a78c5d8ad0cfefebf858e8c28268b7c3): write 1 + x = 2^e (1 + f)
 * with sqrt(2)/2 < 1 + f < sqrt(2) and a correction c / u for the rounding of u = 1 + x, then
 * log(1 + f) = f - (f^2/2 - s (f^2/2 + R(s^2))) with s = f / (2 + f) and a polynomial R of
 * degree 7 in s^2, and add e ln 2 in two parts. The order of the operations is the order of the
 * reference library: in the fused variant the multiply-adds of its FMA build (the polynomial in
 * the pairs (z^2, z^4, z^6) with Horner pieces, the e ln 2 terms) are written out with fma(),
 * the unfused variant rounds every operation on its own.
 *
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 *
 * Special values follow the reference library on x86-64: log1p(-1) = -inf, log1p(+inf) = +inf,
 * log1p(+-0) = +-0, an input NaN is returned quieted with its sign and payload, and an input
 * below -1 (also -inf) returns the x86 default NaN fff8000000000000. These are produced with
 * integer operations, so the GPU returns the same bits. Build requirements as elementary.h.
 */
#pragma once

#include <cstdint>

#include "elementary.h"

namespace tnx_traj {
namespace elem {

TNX_TRAJ_HD double log1p_ref(double x, bool fused);

namespace k {
constexpr double log1p_ln2_upper = 0x1.62e42fee00000p-1;   // ln 2 to 32 bits
constexpr double log1p_ln2_lower = 0x1.a39ef35793c76p-33;  // ln 2 minus the upper part
constexpr double log1p_two_thirds = 0x1.5555555555555p-1;
// R(z) = z (c1 + z c2 + ... + z^6 c7), z = s^2
constexpr double log1p_c1 = 0x1.5555555555593p-1;
constexpr double log1p_c2 = 0x1.999999997fa04p-2;
constexpr double log1p_c3 = 0x1.2492494229359p-2;
constexpr double log1p_c4 = 0x1.c71c51d8e78afp-3;
constexpr double log1p_c5 = 0x1.7466496cb03dep-3;
constexpr double log1p_c6 = 0x1.39a09d078c69fp-3;
constexpr double log1p_c7 = 0x1.2f112df3e5244p-3;
}  // namespace k

namespace detail {

TNX_TRAJ_HD double quotient(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}

// x with the upper 32 bits replaced by `upper`.
TNX_TRAJ_HD double with_upper_word(double x, uint32_t upper) {
    return from_bits64((static_cast<uint64_t>(upper) << 32) | (bits64(x) & 0xffffffffull));
}

template <bool F>
TNX_TRAJ_HD double log1p_body(double x) {
    const uint64_t bits = bits64(x);
    const uint32_t upper = static_cast<uint32_t>(bits >> 32);
    const uint32_t magnitude = upper & 0x7fffffffu;
    const bool negative = (upper & 0x80000000u) != 0;

    if (is_nan_bits(bits)) return quieted(bits);
    if (negative && magnitude >= 0x3ff00000u) {
        // x <= -1
        return bits == 0xbff0000000000000ull ? from_bits64(f64_neg_inf) : from_bits64(f64_x86_default_nan);
    }
    if (bits == f64_pos_inf) return x;

    // Inputs below sqrt(2) - 1 in value that are small in magnitude.
    const bool below_split = negative || upper < 0x3fda827au;
    if (below_split && magnitude < 0x3e200000u) {
        // |x| < 2^-29: x - x^2 / 2, or x itself below 2^-54.
        if (magnitude < 0x3c900000u) return x;
        const double square = mul(x, x);
        if constexpr (F) {
            return fma1(-square, 0.5, x);
        } else {
            return sub(x, mul(square, 0.5));
        }
    }

    // Reduction 1 + x = 2^e (1 + f); `fraction_bits` is 0 exactly when 1 + f is a power of 2.
    int exponent = 0;
    double f = x, correction = 0.0;
    uint32_t fraction_bits = 1;
    // f = x directly for -0x1.2bec4p-2 < x < 0x1.a827ap-2 (the boundary of the reference library)
    const bool direct = below_split && (!negative || magnitude < 0x3fd2bec4u);
    if (!direct) {
        double u;
        if (negative || upper < 0x43400000u) {  // x below 2^53
            u = add(1.0, x);
            const uint32_t u_upper = static_cast<uint32_t>(bits64(u) >> 32);
            exponent = static_cast<int>(u_upper >> 20) - 1023;
            correction = exponent > 0 ? sub(1.0, sub(u, x)) : sub(x, sub(u, 1.0));
            correction = quotient(correction, u);
            fraction_bits = u_upper & 0x000fffffu;
        } else {
            u = x;
            exponent = static_cast<int>(upper >> 20) - 1023;
            fraction_bits = upper & 0x000fffffu;
        }
        if (fraction_bits < 0x6a09eu) {
            u = with_upper_word(u, fraction_bits | 0x3ff00000u);
        } else {
            exponent += 1;
            u = with_upper_word(u, fraction_bits | 0x3fe00000u);
            fraction_bits = (0x00100000u - fraction_bits) >> 2;
        }
        f = sub(u, 1.0);
    }

    const double half_square = mul(mul(0.5, f), f);
    const double e = static_cast<double>(exponent);
    if (fraction_bits == 0) {
        // 1 + f is a power of 2 up to the bits below the leading 20 of the fraction.
        if (f == 0.0) {
            if (exponent == 0) return 0.0;
            const double low = madd<F>(e, k::log1p_ln2_lower, correction);
            if constexpr (F) {
                return fma1(e, k::log1p_ln2_upper, low);
            } else {
                return add(mul(e, k::log1p_ln2_upper), low);
            }
        }
        double t;
        if constexpr (F) {
            t = fma1(-f, k::log1p_two_thirds, 1.0);
        } else {
            t = sub(1.0, mul(k::log1p_two_thirds, f));
        }
        const double r = mul(t, half_square);
        if (exponent == 0) return sub(f, r);
        const double low = madd<F>(e, k::log1p_ln2_lower, correction);
        const double rest = sub(sub(r, low), f);
        if constexpr (F) {
            return fma1(e, k::log1p_ln2_upper, -rest);
        } else {
            return sub(mul(e, k::log1p_ln2_upper), rest);
        }
    }

    // (the polynomial in pairs of terms, z2 pair2 + z4 pair3 + z6 pair4, not in the Horner form of s_log1p.c: the
    // grouping that gives the results of the reference library bit for bit in both variants)
    const double s = quotient(f, add(f, 2.0));
    const double z = mul(s, s);
    const double z2 = mul(z, z);
    const double z4 = mul(z2, z2);
    const double z6 = mul(z2, z4);
    double poly;
    if constexpr (F) {
        const double pair2 = fma1(z, k::log1p_c3, k::log1p_c2);
        const double pair3 = fma1(z, k::log1p_c5, k::log1p_c4);
        const double pair4 = fma1(z, k::log1p_c7, k::log1p_c6);
        poly = fma1(z6, pair4, fma1(z4, pair3, fma1(z, k::log1p_c1, mul(z2, pair2))));
    } else {
        const double first = mul(z, k::log1p_c1);
        const double pair2 = add(k::log1p_c2, mul(z, k::log1p_c3));
        const double pair3 = add(k::log1p_c4, mul(z, k::log1p_c5));
        const double pair4 = add(k::log1p_c6, mul(z, k::log1p_c7));
        poly = add(add(add(first, mul(z2, pair2)), mul(z4, pair3)), mul(z6, pair4));
    }
    const double t = mul(s, add(poly, half_square));
    if (exponent == 0) return sub(f, sub(half_square, t));
    if constexpr (F) {
        const double low = add(fma1(e, k::log1p_ln2_lower, correction), t);
        return fma1(e, k::log1p_ln2_upper, -sub(sub(half_square, low), f));
    } else {
        const double low = add(t, add(mul(e, k::log1p_ln2_lower), correction));
        return sub(mul(e, k::log1p_ln2_upper), sub(sub(half_square, low), f));
    }
}

}  // namespace detail

TNX_TRAJ_HD double log1p_ref(double x, bool fused) {
    return fused ? detail::log1p_body<true>(x) : detail::log1p_body<false>(x);
}

}  // namespace elem
}  // namespace tnx_traj
