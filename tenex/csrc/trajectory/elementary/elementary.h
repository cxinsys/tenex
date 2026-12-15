/*
 * Elementary functions exp, expf, pow(16, y), log and log10 whose results equal bit for
 * bit those of the C math library of the reference platform (libm 2.39, x86-64 Linux),
 * in its two variants:
 *   fused = true   the results on a CPU with fused multiply-add,
 *   fused = false  the results on a CPU without fused multiply-add.
 * Host and CUDA device; header-only.
 *
 * exp, expf, log and pow(16, y) are ports of the Arm Optimized Routines functions in
 * math/exp.c, math/expf.c, math/log.c, math/pow.c, math/pow_common.h, math/math_err.c
 * and math/math_errf.c, commit 59afb6fed4275e2fc249df49fce43ee5e75af178 of
 * https://github.com/ARM-software/optimized-routines. The tables are in elementary_tables.h.
 * In the fused variant the products that are fused into multiply-adds are written out
 * explicitly with fma(); the unfused variant keeps the source order with one rounding per
 * operation.
 *
 *   Copyright (c) 2017-2026, Arm Limited.
 *   SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception
 *   TENEX uses this code under the MIT license:
 *
 *   Permission is hereby granted, free of charge, to any person obtaining a copy
 *   of this software and associated documentation files (the "Software"), to deal
 *   in the Software without restriction, including without limitation the rights
 *   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *   copies of the Software, and to permit persons to whom the Software is
 *   furnished to do so, subject to the following conditions:
 *
 *   The above copyright notice and this permission notice shall be included in all
 *   copies or substantial portions of the Software.
 *
 *   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 *   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *   SOFTWARE.
 *
 * log10 follows the algorithm of Sun fdlibm e_log10.c as distributed in FreeBSD msun
 * (lib/msun/src/e_log10.c, revision 5aa554c7e5b6fd9042986df07f12ac5687e41392):
 * split off the binary exponent n, then n*log10_2hi + (n*log10_2lo + ivln10*log(x)).
 * Its constants are taken from that file:
 *
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunSoft, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice 
 * is preserved.
 * ====================================================
 *
 * Special values (NaN payloads, signed zeros, default NaNs) follow the reference library
 * on x86-64: an input NaN is returned quieted with its sign and payload, an invalid
 * operation on a non-NaN input returns the x86 default NaN fff8000000000000 (log) or
 * 7ff8000000000000 (log10). These are produced with integer operations, so the GPU
 * (which canonicalises NaN results) returns the same bits.
 *
 * Build requirements:
 *   host:   g++ -std=c++17 -O2 -ffp-contract=off, no fast-math, SSE2 floating point, and
 *           the default MXCSR (no flush-to-zero / denormals-are-zero set in the process);
 *   device: nvcc -std=c++17 --fmad=false; no fast-math.
 * Every product that must stay rounded goes through detail::mul, which on the host hides
 * its result from the compiler with an empty asm statement, so the results do not change
 * even if a translation unit is compiled with contraction enabled (tested with
 * -O3 -march=native -ffp-contract=fast). Device code uses only explicitly rounded
 * intrinsics and rounds subnormal binary32 results with integer arithmetic, so the results
 * are also unchanged with --fmad=true, -ftz=true or --use_fast_math (tested).
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "../common/traj_common.h"  // TNX_TRAJ_HD
#include "elementary_tables.h"

#if defined(__i386__) && !defined(__SSE2_MATH__) && !defined(__CUDA_ARCH__)
#error "the elementary functions need binary64 arithmetic without x87 excess precision (compile with -msse2 -mfpmath=sse)"
#endif
#if defined(__FAST_MATH__) || defined(__USE_FAST_MATH__)
#error "the elementary functions must not be compiled with fast-math"
#endif

namespace tnx_traj {
namespace elem {

// fused = true: the results of the reference library on a CPU with FMA; false: the
// results on a CPU without FMA.
TNX_TRAJ_HD double exp_ref(double x, bool fused);
TNX_TRAJ_HD float expf_ref(float x, bool fused);

// pow(16, y); the smoothing spline evaluates lambda(spar) with it, also on the device.
TNX_TRAJ_HD double pow16_ref(double y, bool fused);  // 16^y
// Natural and base-10 logarithms.
TNX_TRAJ_HD double log_ref(double x, bool fused);
TNX_TRAJ_HD double log10_ref(double x, bool fused);

namespace detail {

// ---------------------------------------------------------------------------------
// Tables: __constant__ on the device, static const on the host, both initialized from
// the same lists in elementary_tables.h.
// ---------------------------------------------------------------------------------
#if defined(__CUDACC__)
static __constant__ uint64_t elem_dev_exp_table[256] = TNX_TRAJ_ELEM_EXP_TABLE_INIT;
static __constant__ uint64_t elem_dev_expf_table[32] = TNX_TRAJ_ELEM_EXPF_TABLE_INIT;
static __constant__ double elem_dev_log_table[256] = TNX_TRAJ_ELEM_LOG_TABLE_INIT;
static __constant__ double elem_dev_log_table2[256] = TNX_TRAJ_ELEM_LOG_TABLE2_INIT;
static __constant__ double elem_dev_powlog_table[384] = TNX_TRAJ_ELEM_POWLOG_TABLE_INIT;
#endif
static const uint64_t elem_host_exp_table[256] = TNX_TRAJ_ELEM_EXP_TABLE_INIT;
static const uint64_t elem_host_expf_table[32] = TNX_TRAJ_ELEM_EXPF_TABLE_INIT;
static const double elem_host_log_table[256] = TNX_TRAJ_ELEM_LOG_TABLE_INIT;
static const double elem_host_log_table2[256] = TNX_TRAJ_ELEM_LOG_TABLE2_INIT;
static const double elem_host_powlog_table[384] = TNX_TRAJ_ELEM_POWLOG_TABLE_INIT;

#if defined(__CUDA_ARCH__)
#define TNX_TRAJ_ELEM_TABLE(name) elem_dev_##name
#else
#define TNX_TRAJ_ELEM_TABLE(name) elem_host_##name
#endif

TNX_TRAJ_HD uint64_t exp_table(uint64_t i) { return TNX_TRAJ_ELEM_TABLE(exp_table)[i]; }
TNX_TRAJ_HD uint64_t expf_table(uint64_t i) { return TNX_TRAJ_ELEM_TABLE(expf_table)[i]; }
TNX_TRAJ_HD double log_table(uint32_t i) { return TNX_TRAJ_ELEM_TABLE(log_table)[i]; }
TNX_TRAJ_HD double log_table2(uint32_t i) { return TNX_TRAJ_ELEM_TABLE(log_table2)[i]; }
TNX_TRAJ_HD double powlog_table(uint32_t i) { return TNX_TRAJ_ELEM_TABLE(powlog_table)[i]; }

#undef TNX_TRAJ_ELEM_TABLE

// ---------------------------------------------------------------------------------
// Bit casts and explicitly rounded arithmetic.
// ---------------------------------------------------------------------------------
TNX_TRAJ_HD uint64_t bits64(double x) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint64_t>(__double_as_longlong(x));
#else
    uint64_t u;
    std::memcpy(&u, &x, sizeof u);
    return u;
#endif
}

TNX_TRAJ_HD double from_bits64(uint64_t u) {
#if defined(__CUDA_ARCH__)
    return __longlong_as_double(static_cast<long long>(u));
#else
    double x;
    std::memcpy(&x, &u, sizeof x);
    return x;
#endif
}

TNX_TRAJ_HD uint32_t bits32(float x) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(x);
#else
    uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    return u;
#endif
}

TNX_TRAJ_HD float from_bits32(uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float x;
    std::memcpy(&x, &u, sizeof x);
    return x;
#endif
}

// Host: make a rounded value opaque so that it cannot be contracted into an fma.
TNX_TRAJ_HD double opaque(double v) {
#if !defined(__CUDA_ARCH__) && (defined(__GNUC__) || defined(__clang__))
#if defined(__x86_64__) || (defined(__i386__) && defined(__SSE2_MATH__))
    __asm__("" : "+x"(v));
#elif defined(__aarch64__)
    __asm__("" : "+w"(v));
#endif
#endif
    return v;
}

TNX_TRAJ_HD double add(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}

TNX_TRAJ_HD double sub(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dsub_rn(a, b);
#else
    return a - b;
#endif
}

TNX_TRAJ_HD double mul(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dmul_rn(a, b);
#else
    return opaque(a * b);
#endif
}

// One rounding of a*b + c.
TNX_TRAJ_HD double fma1(double a, double b, double c) {
#if defined(__CUDA_ARCH__)
    return __fma_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

// a*b + c as the build with fused multiply-add evaluates it (F = true: one rounding) or
// as the build without it does (two roundings).
template <bool F>
TNX_TRAJ_HD double madd(double a, double b, double c) {
    if constexpr (F) {
        return fma1(a, b, c);
    } else {
        return add(mul(a, b), c);
    }
}

// Round a non-negative double to binary32 (round to nearest, ties to even).
TNX_TRAJ_HD float to_float(double y) {
#if defined(__CUDA_ARCH__)
    if (y < 0x1p-126) {
        // Subnormal binary32 range: y*2^149 is exact, and rounding it to an integer m
        // (ties to even) gives the binary32 bit pattern m (m = 2^23 is the smallest normal).
        // Done in binary64 so that -ftz=true, which flushes the f64->f32 conversion, cannot
        // change the result.
        return __uint_as_float(static_cast<uint32_t>(rint(__dmul_rn(y, 0x1p149))));
    }
    return __double2float_rn(y);
#else
    return static_cast<float>(y);
#endif
}

constexpr uint64_t f64_sign = 0x8000000000000000ull;
constexpr uint64_t f64_abs_mask = 0x7fffffffffffffffull;
constexpr uint64_t f64_quiet = 0x0008000000000000ull;
constexpr uint64_t f64_pos_inf = 0x7ff0000000000000ull;
constexpr uint64_t f64_neg_inf = 0xfff0000000000000ull;
constexpr uint64_t f64_x86_default_nan = 0xfff8000000000000ull;
constexpr uint64_t f64_positive_default_nan = 0x7ff8000000000000ull;
constexpr uint64_t f64_one = 0x3ff0000000000000ull;
constexpr uint32_t f32_quiet = 0x00400000u;

TNX_TRAJ_HD bool is_nan_bits(uint64_t u) { return (u & f64_abs_mask) > f64_pos_inf; }
// x86 arithmetic on one NaN operand returns that NaN with the quiet bit set.
TNX_TRAJ_HD double quieted(uint64_t u) { return from_bits64(u | f64_quiet); }

// ---------------------------------------------------------------------------------
// exp (Arm math/exp.c).
// ---------------------------------------------------------------------------------

// Result scale*(1 + tmp) when 2^(k/N) is outside the normal range. The exponent field of
// sbits may have wrapped; (int32_t)ki is the reduction index k (sign tells direction).
template <bool F>
TNX_TRAJ_HD double exp_outside_normal(double tmp, uint64_t sbits, uint64_t ki) {
    if ((ki & 0x80000000u) == 0) {
        // Positive k: the exponent field of sbits can be up to 460 above the binary64
        // range, so scale is built 2^1009 smaller and the result scaled back.
        sbits -= 1009ull << 52;
        const double scale = from_bits64(sbits);
        return mul(madd<F>(scale, tmp, scale), 0x1p1009);
    }
    // Negative k: the result is rounded to 53 bits before it is scaled into the
    // subnormal range, so that it is rounded only once there.
    sbits += 1022ull << 52;
    const double scale = from_bits64(sbits);
    const double st = mul(scale, tmp);  // shared product: rounded in both builds
    double y = add(scale, st);
    if (y < 1.0) {
        double lo = add(sub(scale, y), st);
        const double hi = add(1.0, y);
        lo = add(add(sub(1.0, hi), y), lo);
        y = sub(add(hi, lo), 1.0);
        if (y == 0.0) y = 0.0;
    }
    return mul(y, 0x1p-1022);
}

template <bool F>
TNX_TRAJ_HD double exp_body(double x) {
    const uint64_t ix = bits64(x);
    // Exponent fields: 0x1p-54 -> 0x3c9, 512 -> 0x408, 1024 -> 0x409, inf -> 0x7ff.
    uint32_t abstop = static_cast<uint32_t>(ix >> 52) & 0x7ffu;
    if (abstop - 0x3c9u >= 0x408u - 0x3c9u) {
        if (abstop - 0x3c9u >= 0x80000000u) {
            // |x| < 2^-54 (also zero and subnormal x).
            return add(1.0, x);
        }
        if (abstop >= 0x409u) {
            if (ix == f64_neg_inf) return 0.0;
            if (abstop >= 0x7ffu) {
                // +inf -> +inf, NaN -> quieted NaN (1.0 + x).
                return is_nan_bits(ix) ? quieted(ix) : from_bits64(f64_pos_inf);
            }
            // Certain underflow to +0 or overflow to +inf.
            return (ix >> 63) ? 0.0 : from_bits64(f64_pos_inf);
        }
        abstop = 0;  // 512 <= |x| < 1024: scale handled separately below
    }

    // exp(x) = 2^(k/N) * exp(r), x = k*ln2/N + r, |r| <= ln2/(2N).
    double kd = madd<F>(k::exp_inv_ln2_n, x, k::exp_round_shift);
    const uint64_t ki = bits64(kd);
    kd = sub(kd, k::exp_round_shift);
    const double r = madd<F>(kd, k::exp_neg_ln2_lo_n, madd<F>(kd, k::exp_neg_ln2_hi_n, x));
    const uint64_t idx = 2 * (ki % 128u);
    const uint64_t top = ki << (52 - k::exp_bits);
    const double tail = from_bits64(exp_table(idx));
    const uint64_t sbits = exp_table(idx + 1) + top;
    const double r2 = mul(r, r);
    // tmp = tail + r + r2*(c2 + r*c3) + r2*r2*(c4 + r*c5)
    const double tmp = madd<F>(mul(r2, r2), madd<F>(r, k::exp_c5, k::exp_c4),
                               madd<F>(r2, madd<F>(r, k::exp_c3, k::exp_c2), add(tail, r)));
    if (abstop == 0) return exp_outside_normal<F>(tmp, sbits, ki);
    const double scale = from_bits64(sbits);
    return madd<F>(scale, tmp, scale);
}

// ---------------------------------------------------------------------------------
// expf (Arm math/expf.c, with the shared 2^(i/32) table).
// ---------------------------------------------------------------------------------
template <bool F>
TNX_TRAJ_HD float expf_body(float x) {
    const uint32_t ix = bits32(x);
    // Exponent fields (12 top bits without sign): 88.0f -> 0x42b, inf -> 0x7f8.
    const uint32_t abstop = (ix >> 20) & 0x7ffu;
    if (abstop >= 0x42bu) {
        if (ix == 0xff800000u) return 0.0f;
        if (abstop >= 0x7f8u) {
            // +inf -> +inf, NaN -> quieted NaN (x + x).
            return ((ix & 0x7fffffffu) > 0x7f800000u) ? from_bits32(ix | f32_quiet)
                                                       : from_bits32(0x7f800000u);
        }
        if (x > 0x1.62e42ep6f) return from_bits32(0x7f800000u);  // overflow: +inf
        if (x < -0x1.9fe368p6f) return 0.0f;                     // underflow: +0
    }

    const double xd = static_cast<double>(x);  // exact
    // z = x*N/ln2 = k + r, |r| <= 1/2.
    double kd = madd<F>(k::expf_inv_ln2_n, xd, k::expf_round_shift);
    const uint64_t ki = bits64(kd);
    kd = sub(kd, k::expf_round_shift);
    double r;
    if constexpr (F) {
        r = fma1(k::expf_inv_ln2_n, xd, -kd);
    } else {
        r = sub(mul(k::expf_inv_ln2_n, xd), kd);
    }
    // exp(x) = 2^(k/N) * 2^(r/N) ~= s * (p0*r^3 + p1*r^2 + p2*r + 1)
    const uint64_t t = expf_table(ki % 32u) + (ki << (52 - k::expf_bits));
    const double s = from_bits64(t);
    const double z = madd<F>(k::expf_p0, r, k::expf_p1);
    const double r2 = mul(r, r);
    double y = madd<F>(k::expf_p2, r, 1.0);
    y = madd<F>(z, r2, y);
    y = mul(y, s);
    return to_float(y);
}

// ---------------------------------------------------------------------------------
// log (Arm math/log.c). The fused build uses r = fma(z, invc, -1); the unfused build
// uses r = (z - chi - clo)*invc with the second table (upstream HAVE_FAST_FMA switch).
// ---------------------------------------------------------------------------------
TNX_TRAJ_HD double log_invalid(uint64_t ix) {
    // (x - x)/(x - x): NaN input -> quieted input, otherwise the x86 default NaN.
    return is_nan_bits(ix) ? quieted(ix) : from_bits64(f64_x86_default_nan);
}

template <bool F>
TNX_TRAJ_HD double log_body(double x) {
    uint64_t ix = bits64(x);
    const uint32_t top = static_cast<uint32_t>(ix >> 48);
    constexpr uint64_t near_lo = 0x3fee000000000000ull;  // bits of 1 - 0x1p-4
    constexpr uint64_t near_hi = 0x3ff1090000000000ull;  // bits of 1 + 0x1.09p-4
    if (ix - near_lo < near_hi - near_lo) {
        // x close to 1.
        if (ix == f64_one) return 0.0;
        const double r = sub(x, 1.0);
        const double r2 = mul(r, r);
        const double r3 = mul(r, r2);
        // r3 * (b1 + r b2 + r2 b3 + r3 (b4 + r b5 + r2 b6 + r3 (b7 + r b8 + r2 b9 + r3 b10)))
        const double p3 =
            madd<F>(r3, k::log_b10, madd<F>(r2, k::log_b9, madd<F>(r, k::log_b8, k::log_b7)));
        const double p2 =
            madd<F>(p3, r3, madd<F>(r2, k::log_b6, madd<F>(r, k::log_b5, k::log_b4)));
        const double p1 =
            madd<F>(p2, r3, madd<F>(r2, k::log_b3, madd<F>(r, k::log_b2, k::log_b1)));
        // Split r = rhi + rlo with rhi*rhi exact, then hi + lo = r + b0*r*r.
        double rhi, hi, lo;
        if constexpr (F) {
            const double t = fma1(r, 0x1p27, r);
            rhi = fma1(-0x1p27, r, t);
        } else {
            const double w = mul(r, 0x1p27);
            rhi = sub(add(r, w), w);
        }
        const double rlo = sub(r, rhi);
        const double rr = mul(rhi, rhi);
        if constexpr (F) {
            hi = fma1(rr, k::log_b0, r);
            lo = fma1(rr, k::log_b0, sub(r, hi));
        } else {
            const double w = mul(rr, k::log_b0);
            hi = add(r, w);
            lo = add(sub(r, hi), w);
        }
        lo = madd<F>(mul(k::log_b0, rlo), add(rhi, r), lo);
        const double y = madd<F>(p1, r3, lo);
        return add(y, hi);
    }
    if (top - 0x0010u >= 0x7ff0u - 0x0010u) {
        // x < 0x1p-1022, x negative, inf or NaN.
        if (ix * 2 == 0) return from_bits64(f64_neg_inf);  // log(+-0) = -inf
        if (ix == f64_pos_inf) return x;
        if ((top & 0x8000u) || (top & 0x7ff0u) == 0x7ff0u) return log_invalid(ix);
        // Subnormal: normalize (the product is exact).
        ix = bits64(mul(x, 0x1p52));
        ix -= 52ull << 52;
    }

    // x = 2^k z with z in [0x1.6p-1, 0x1.6p0); table interval i contains z.
    constexpr uint64_t off = 0x3fe6000000000000ull;
    const uint64_t tmp = ix - off;
    const uint32_t i = static_cast<uint32_t>((tmp >> (52 - k::log_bits)) % 128u);
    const int kexp = static_cast<int>(static_cast<int64_t>(tmp) >> 52);
    const uint64_t iz = ix - (tmp & (0xfffull << 52));
    const double invc = log_table(2 * i);
    const double logc = log_table(2 * i + 1);
    const double z = from_bits64(iz);

    double r;
    if constexpr (F) {
        r = fma1(z, invc, -1.0);
    } else {
        r = mul(sub(sub(z, log_table2(2 * i)), log_table2(2 * i + 1)), invc);
    }
    const double kd = static_cast<double>(kexp);
    // Split k*ln2 + log(c) + r into a leading part hi and a small correction lo.
    const double w = madd<F>(kd, k::log_ln2_hi, logc);
    const double hi = add(w, r);
    const double lo = madd<F>(kd, k::log_ln2_lo, add(sub(w, hi), r));
    // The polynomial in r approximates log1p(r) - r; it is added to lo first and to hi
    // last.
    const double r2 = mul(r, r);
    const double p = madd<F>(r2, madd<F>(r, k::log_a4, k::log_a3), madd<F>(r, k::log_a2, k::log_a1));
    const double y = madd<F>(mul(r, r2), p, madd<F>(r2, k::log_a0, lo));
    return add(y, hi);
}

// ---------------------------------------------------------------------------------
// pow(16, y) (Arm math/pow.c with x = 16; sign_bias = 0 since x > 0).
// ---------------------------------------------------------------------------------

// log(x) = hi + tail with about 15 extra bits, for normal positive x given as bits.
template <bool F>
TNX_TRAJ_HD double pow_log_part(uint64_t ix, double* tail) {
    constexpr uint64_t off = 0x3fe6955500000000ull;
    const uint64_t tmp = ix - off;
    const uint32_t i = static_cast<uint32_t>((tmp >> (52 - k::powlog_bits)) % 128u);
    const int kexp = static_cast<int>(static_cast<int64_t>(tmp) >> 52);
    const uint64_t iz = ix - (tmp & (0xfffull << 52));
    const double z = from_bits64(iz);
    const double kd = static_cast<double>(kexp);
    const double invc = powlog_table(3 * i);
    const double logc = powlog_table(3 * i + 1);
    const double logctail = powlog_table(3 * i + 2);

    double r, rhi = 0.0, rlo = 0.0;
    if constexpr (F) {
        r = fma1(z, invc, -1.0);
    } else {
        // z = zhi + zlo with zhi*invc - 1 and zlo*invc exact.
        const double zhi = from_bits64((iz + (1ull << 31)) & (~0ull << 32));
        const double zlo = sub(z, zhi);
        rhi = sub(mul(zhi, invc), 1.0);
        rlo = mul(zlo, invc);
        r = add(rhi, rlo);
    }
    // k*ln2 + log(c) + r
    const double t1 = madd<F>(kd, k::powlog_ln2_hi, logc);
    const double t2 = add(t1, r);
    const double lo1 = madd<F>(kd, k::powlog_ln2_lo, logctail);
    const double lo2 = add(sub(t1, t2), r);
    const double ar = mul(k::powlog_a0, r);  // a0 = -0.5
    const double ar2 = mul(r, ar);
    const double ar3 = mul(r, ar2);
    double hi, lo3, lo4;
    if constexpr (F) {
        hi = add(t2, ar2);
        lo3 = fma1(ar, r, -ar2);
        lo4 = add(sub(t2, hi), ar2);
    } else {
        const double arhi = mul(k::powlog_a0, rhi);
        const double arhi2 = mul(rhi, arhi);
        hi = add(t2, arhi2);
        lo3 = mul(rlo, add(ar, arhi));
        lo4 = add(sub(t2, hi), arhi2);
    }
    // p = log1p(r) - r - a0*r*r
    //   = ar3*(a1 + r a2 + ar2 (a3 + r a4 + ar2 (a5 + r a6)))
    const double q3 = madd<F>(r, k::powlog_a6, k::powlog_a5);
    const double q2 = madd<F>(q3, ar2, madd<F>(r, k::powlog_a4, k::powlog_a3));
    const double q1 = madd<F>(ar2, q2, madd<F>(r, k::powlog_a2, k::powlog_a1));
    const double lo = madd<F>(ar3, q1, add(add(add(lo1, lo2), lo3), lo4));
    const double y = add(hi, lo);
    *tail = add(sub(hi, y), lo);
    return y;
}

// Result scale*(1 + tmp) outside the normal range (positive results only).
template <bool F>
TNX_TRAJ_HD double pow_exp_outside_normal(double tmp, uint64_t sbits, uint64_t ki) {
    if ((ki & 0x80000000u) == 0) {
        sbits -= 1009ull << 52;
        const double scale = from_bits64(sbits);
        // (The unfused build's adjustment for directed rounding never applies in
        // round-to-nearest.)
        return mul(madd<F>(scale, tmp, scale), 0x1p1009);
    }
    sbits += 1022ull << 52;
    const double scale = from_bits64(sbits);
    const double st = mul(scale, tmp);
    double y = add(scale, st);
    if ((bits64(y) & f64_abs_mask) < f64_one) {  // |y| < 1
        const double one = (y < 0.0) ? -1.0 : 1.0;
        double lo = add(sub(scale, y), st);
        const double hi = add(one, y);
        lo = add(add(sub(one, hi), y), lo);
        y = sub(add(hi, lo), one);
        if (y == 0.0) y = from_bits64(sbits & f64_sign);
    }
    return mul(y, 0x1p-1022);
}

// exp(x + xtail), |xtail| < 2^-8/N.
template <bool F>
TNX_TRAJ_HD double pow_exp_part(double x, double xtail) {
    const uint64_t ix = bits64(x);
    uint32_t abstop = static_cast<uint32_t>(ix >> 52) & 0x7ffu;
    if (abstop - 0x3c9u >= 0x408u - 0x3c9u) {
        if (abstop - 0x3c9u >= 0x80000000u) return add(1.0, x);
        if (abstop >= 0x409u) return (ix >> 63) ? 0.0 : from_bits64(f64_pos_inf);
        abstop = 0;
    }
    double kd = madd<F>(k::exp_inv_ln2_n, x, k::exp_round_shift);
    const uint64_t ki = bits64(kd);
    kd = sub(kd, k::exp_round_shift);
    double r = madd<F>(kd, k::exp_neg_ln2_lo_n, madd<F>(kd, k::exp_neg_ln2_hi_n, x));
    r = add(r, xtail);
    const uint64_t idx = 2 * (ki % 128u);
    const uint64_t top = ki << (52 - k::exp_bits);
    const double tail = from_bits64(exp_table(idx));
    const uint64_t sbits = exp_table(idx + 1) + top;
    const double r2 = mul(r, r);
    const double tmp = madd<F>(mul(r2, r2), madd<F>(r, k::exp_c5, k::exp_c4),
                               madd<F>(r2, madd<F>(r, k::exp_c3, k::exp_c2), add(tail, r)));
    if (abstop == 0) return pow_exp_outside_normal<F>(tmp, sbits, ki);
    const double scale = from_bits64(sbits);
    return madd<F>(scale, tmp, scale);
}

template <bool F>
TNX_TRAJ_HD double pow16_body(double y) {
    constexpr uint64_t ix = 0x4030000000000000ull;  // bits of 16.0
    const uint64_t iy = bits64(y);
    const uint32_t topy = static_cast<uint32_t>(iy >> 52);
    if ((topy & 0x7ffu) - 0x3beu >= 0x43eu - 0x3beu) {
        // |y| < 2^-65, |y| >= 2^63, zero, inf or NaN.
        if (2 * iy - 1 >= 2 * f64_pos_inf - 1) {
            if (2 * iy == 0) return 1.0;
            if (is_nan_bits(iy)) return quieted(iy);  // x + y
            return (iy >> 63) ? 0.0 : from_bits64(f64_pos_inf);
        }
        if ((topy & 0x7ffu) < 0x3beu) return add(1.0, y);  // 16^y ~= 1 + y*log(16)
        return (topy < 0x800u) ? from_bits64(f64_pos_inf) : 0.0;
    }
    double lo;
    const double hi = pow_log_part<F>(ix, &lo);
    double ehi, elo;
    if constexpr (F) {
        ehi = mul(y, hi);
        elo = fma1(y, lo, fma1(y, hi, -ehi));
    } else {
        const double yhi = from_bits64(iy & (~0ull << 27));
        const double ylo = sub(y, yhi);
        const double lhi = from_bits64(bits64(hi) & (~0ull << 27));
        const double llo = add(sub(hi, lhi), lo);
        ehi = mul(yhi, lhi);
        elo = add(mul(ylo, lhi), mul(y, llo));
    }
    return pow_exp_part<F>(ehi, elo);
}

// ---------------------------------------------------------------------------------
// log10 (fdlibm algorithm, FreeBSD msun e_log10.c revision 5aa554c).
// ---------------------------------------------------------------------------------
template <bool F>
TNX_TRAJ_HD double log10_body(double x) {
    constexpr double two54 = 1.80143985094819840000e+16;     // 0x43500000 00000000
    constexpr double ivln10 = 4.34294481903251816668e-01;    // 0x3FDBCB7B 1526E50E
    constexpr double log10_2hi = 3.01029995663611771306e-01; // 0x3FD34413 509F6000
    constexpr double log10_2lo = 3.69423907715893078616e-13; // 0x3D59FEF3 11F12B36
    uint64_t ux = bits64(x);
    int32_t hx = static_cast<int32_t>(ux >> 32);
    const uint32_t lx = static_cast<uint32_t>(ux);
    int32_t kexp = 0;
    if (hx < 0x00100000) {
        // x < 2^-1022: zero, subnormal or negative (including -inf and negative NaNs).
        if (((hx & 0x7fffffff) | static_cast<int32_t>(lx)) == 0) return from_bits64(f64_neg_inf);
        if (hx < 0) {
            // Negative NaN -> quieted input; other negative x -> positive default NaN
            // (reference behavior).
            return is_nan_bits(ux) ? quieted(ux) : from_bits64(f64_positive_default_nan);
        }
        kexp -= 54;
        x = mul(x, two54);  // exact
        ux = bits64(x);
        hx = static_cast<int32_t>(ux >> 32);
    }
    if (hx >= 0x7ff00000) {
        // +inf -> +inf, positive NaN -> quieted (x + x).
        return is_nan_bits(ux) ? quieted(ux) : x;
    }
    kexp += (hx >> 20) - 1023;
    const int32_t i = static_cast<int32_t>((static_cast<uint32_t>(kexp) & 0x80000000u) >> 31);
    hx = (hx & 0x000fffff) | ((0x3ff - i) << 20);
    const double y = static_cast<double>(kexp + i);
    x = from_bits64((static_cast<uint64_t>(static_cast<uint32_t>(hx)) << 32) | (ux & 0xffffffffull));
    const double z = add(mul(y, log10_2lo), mul(ivln10, log_body<F>(x)));
    return add(z, mul(y, log10_2hi));
}

}  // namespace detail

// ---------------------------------------------------------------------------------
// Public functions.
// ---------------------------------------------------------------------------------
TNX_TRAJ_HD double exp_ref(double x, bool fused) {
    return fused ? detail::exp_body<true>(x) : detail::exp_body<false>(x);
}

TNX_TRAJ_HD float expf_ref(float x, bool fused) {
    return fused ? detail::expf_body<true>(x) : detail::expf_body<false>(x);
}

TNX_TRAJ_HD double pow16_ref(double y, bool fused) {
    return fused ? detail::pow16_body<true>(y) : detail::pow16_body<false>(y);
}

TNX_TRAJ_HD double log_ref(double x, bool fused) {
    return fused ? detail::log_body<true>(x) : detail::log_body<false>(x);
}

TNX_TRAJ_HD double log10_ref(double x, bool fused) {
    return fused ? detail::log10_body<true>(x) : detail::log10_body<false>(x);
}

}  // namespace elem
}  // namespace tnx_traj
