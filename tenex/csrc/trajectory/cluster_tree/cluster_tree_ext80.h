// Binary80 (x87 double-extended) arithmetic on finite values in portable integer code,
// used for two results: the ext-sum of the edge gains (terms accumulated in binary80 in
// index order, rounded once to binary64, any magnitude above DBL_MAX reported as an
// infinity) and the mean of two values in the outgroup median (two-pass binary80 mean,
// one rounding).
// References: IEEE 754-2019 sections 4-6; Knuth, TAOCP Vol. 2, section 4.2.1.
//
// A value has a 64-bit significand with an explicit integer bit; every operation rounds
// to nearest, ties to even. Values derived from binary64 inputs never reach the binary80
// overflow or subnormal range, so neither is modeled. Conversions to binary64 round to
// nearest even with gradual underflow. Non-finite inputs are rejected by the callers.
// The functions compile for the host and, in CUDA translation units, for the device
// (TNX_TRAJ_HD), with the same results.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "../../portable_int128.h"
#include "../common/traj_common.h"

namespace tnx_traj::mst::detail {

TNX_TRAJ_HD uint64_t ext80_bits_of(double v) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint64_t>(__double_as_longlong(v));
#else
    uint64_t bits;
    std::memcpy(&bits, &v, sizeof bits);
    return bits;
#endif
}

TNX_TRAJ_HD double ext80_double_of(uint64_t bits) {
#if defined(__CUDA_ARCH__)
    return __longlong_as_double(static_cast<long long>(bits));
#else
    double out;
    std::memcpy(&out, &bits, sizeof out);
    return out;
#endif
}

// Leading zero bits of a non-zero value.
TNX_TRAJ_HD int ext80_clz64(uint64_t v) {
#if defined(__CUDA_ARCH__)
    return __clzll(static_cast<long long>(v));
#elif defined(_MSC_VER)
    return tnx_wide::count_leading_zeros64(v);
#else
    return __builtin_clzll(v);
#endif
}

TNX_TRAJ_HD bool ext80_finite(double v) {
    return (ext80_bits_of(v) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

struct Ext80 {
    bool neg = false;
    int32_t exp = 0;     // value = (-1)^neg * sig * 2^exp
    uint64_t sig = 0;    // 0 (a signed zero) or in [2^63, 2^64)
};

TNX_TRAJ_HD Ext80 ext80_from_double(double v) {
    const uint64_t bits = ext80_bits_of(v);
    Ext80 r;
    r.neg = (bits >> 63) != 0;
    const int32_t field = static_cast<int32_t>((bits >> 52) & 0x7ffu);
    uint64_t frac = bits & ((static_cast<uint64_t>(1) << 52) - 1);
    if (field == 0 && frac == 0) return r;                       // signed zero
    int32_t e;
    if (field == 0) {
        e = -1074;
    } else {
        frac |= static_cast<uint64_t>(1) << 52;
        e = field - 1075;
    }
    const int lz = ext80_clz64(frac);
    r.sig = frac << lz;
    r.exp = e - lz;
    return r;
}

TNX_TRAJ_HD Ext80 ext80_negate(Ext80 x) {
    x.neg = !x.neg;
    return x;
}

// Exact division by 2 (exponent decrement).
TNX_TRAJ_HD Ext80 ext80_halve(Ext80 x) {
    if (x.sig != 0) x.exp -= 1;
    return x;
}

TNX_TRAJ_HD int ext80_clz128(tnx_uint128 v) {
    const uint64_t hi = static_cast<uint64_t>(v >> 64);
    if (hi != 0) return ext80_clz64(hi);
    return 64 + ext80_clz64(static_cast<uint64_t>(v));           // v != 0 here
}

// x + y with one binary80 rounding (IEEE signed-zero rules for exact zero results).
TNX_TRAJ_HD Ext80 ext80_add(Ext80 x, Ext80 y) {
    if (x.sig == 0 && y.sig == 0) {
        Ext80 z;
        z.neg = x.neg && y.neg;
        return z;
    }
    if (x.sig == 0) return y;
    if (y.sig == 0) return x;
    if (y.exp > x.exp || (y.exp == x.exp && y.sig > x.sig)) {     // order: |x| >= |y|
        const Ext80 t = x;
        x = y;
        y = t;
    }
    if (x.neg != y.neg && x.exp == y.exp && x.sig == y.sig) return Ext80{};   // exact cancellation: +0
    using u128 = tnx_uint128;
    const int32_t shift = x.exp - y.exp;                          // >= 0
    const u128 xv = static_cast<u128>(x.sig) << 64;               // value x.sig * 2^x.exp
    const u128 y_full = static_cast<u128>(y.sig) << 64;
    u128 yv = 0;
    bool sticky = false;
    if (shift == 0) {
        yv = y_full;
    } else if (shift < 128) {
        yv = y_full >> shift;
        sticky = (y_full << (128 - shift)) != 0;
    } else {
        sticky = true;                                            // y.sig != 0
    }
    int32_t out_exp = x.exp;
    u128 r;
    if (x.neg == y.neg) {
        r = xv + yv;
        if (r < xv) {                                             // carry out of bit 127
            sticky = sticky || (r & 1u) != 0;
            r = (r >> 1) | (static_cast<u128>(1) << 127);
            out_exp += 1;
        }
    } else {
        // The true difference lies in (xv - yv - 1, xv - yv) when bits were dropped; a
        // shift by 2 or more bits below happens only when shift <= 1 (nothing dropped).
        r = xv - yv - (sticky ? 1u : 0u);
        const int lz = ext80_clz128(r);
        r <<= lz;
        out_exp -= lz;
    }
    uint64_t hi = static_cast<uint64_t>(r >> 64);
    const uint64_t lo = static_cast<uint64_t>(r);
    const uint64_t half = static_cast<uint64_t>(1) << 63;
    if (lo > half || (lo == half && (sticky || (hi & 1u) != 0))) {
        hi += 1;
        if (hi == 0) {
            hi = half;
            out_exp += 1;
        }
    }
    Ext80 out;
    out.neg = x.neg;
    out.exp = out_exp;
    out.sig = hi;
    return out;
}

// Conversion to binary64, round to nearest even, gradual underflow. With
// sum_overflow_rule a magnitude above DBL_MAX gives an infinity even if it would round
// down to DBL_MAX (the ext-sum contract above); otherwise only a rounded magnitude of
// 2^1024 overflows.
TNX_TRAJ_HD double ext80_to_double(const Ext80& x, bool sum_overflow_rule) {
    uint64_t bits;
    if (x.sig == 0) {
        bits = 0;
    } else {
        const int32_t lead = x.exp + 63;                          // exponent of the leading bit
        const uint64_t dbl_max_sig = ((static_cast<uint64_t>(1) << 53) - 1) << 11;
        if (lead > 1023 || (sum_overflow_rule && lead == 1023 && x.sig > dbl_max_sig)) {
            bits = 0x7ff0000000000000ULL;
        } else if (lead >= -1022) {
            uint64_t mant = x.sig >> 11;
            const uint64_t rem = x.sig & 0x7ffu;
            int32_t e = lead;
            if (rem > 0x400u || (rem == 0x400u && (mant & 1u) != 0)) {
                mant += 1;
                if (mant == (static_cast<uint64_t>(1) << 53)) {
                    mant >>= 1;
                    e += 1;
                }
            }
            bits = e > 1023 ? 0x7ff0000000000000ULL
                            : (static_cast<uint64_t>(e + 1023) << 52) |
                                  (mant & ((static_cast<uint64_t>(1) << 52) - 1));
        } else {
            // Subnormal result in units of 2^-1074; x.exp < -1085.
            const int32_t shift = -1074 - x.exp;                  // > 11
            uint64_t mant = 0;
            bool above_half = false, at_half = false;
            if (shift < 64) {
                mant = x.sig >> shift;
                const uint64_t rem = x.sig & ((static_cast<uint64_t>(1) << shift) - 1);
                const uint64_t h = static_cast<uint64_t>(1) << (shift - 1);
                above_half = rem > h;
                at_half = rem == h;
            } else if (shift == 64) {
                const uint64_t h = static_cast<uint64_t>(1) << 63;
                above_half = x.sig > h;
                at_half = x.sig == h;
            }
            if (above_half || (at_half && (mant & 1u) != 0)) mant += 1;
            bits = mant;                                          // 2^52 encodes the smallest normal
        }
    }
    if (x.neg) bits |= 0x8000000000000000ULL;
    return ext80_double_of(bits);
}

// Sequential binary80 accumulation from +0 (the ext-sum).
class Ext80Accumulator {
public:
    TNX_TRAJ_HD void add(double term) { acc_ = ext80_add(acc_, ext80_from_double(term)); }
    TNX_TRAJ_HD void halve() { acc_ = ext80_halve(acc_); }
    TNX_TRAJ_HD double to_double() const {
        return ext80_to_double(acc_, /*sum_overflow_rule=*/true);
    }

private:
    Ext80 acc_;          // +0
};

// Ext-sum of finite terms in index order (binary80 accumulation, one rounding).
TNX_TRAJ_HD double ext_sum(const double* terms, int64_t count) {
    Ext80Accumulator acc;
    for (int64_t i = 0; i < count; ++i) acc.add(terms[i]);
    return acc.to_double();
}

// Two-pass binary80 mean of the two finite values a, b, rounded once.
TNX_TRAJ_HD double mean_of_two(double a, double b) {
    const Ext80 xa = ext80_from_double(a), xb = ext80_from_double(b);
    const Ext80 s = ext80_add(ext80_add(Ext80{}, xa), xb);
    if (ext80_finite(ext80_to_double(s, false))) {
        const Ext80 m0 = ext80_halve(s);                         // S / 2, exact
        if (!ext80_finite(ext80_to_double(m0, false))) return ext80_to_double(m0, false);
        const Ext80 t = ext80_add(ext80_add(Ext80{}, ext80_add(xa, ext80_negate(m0))),
                                  ext80_add(xb, ext80_negate(m0)));
        return ext80_to_double(ext80_add(m0, ext80_halve(t)), false);
    }
    const Ext80 m0 = ext80_add(ext80_add(Ext80{}, ext80_from_double(a / 2.0)),
                               ext80_from_double(b / 2.0));
    if (!ext80_finite(ext80_to_double(m0, false))) return ext80_to_double(m0, false);
    const Ext80 t = ext80_add(ext80_add(Ext80{}, ext80_halve(ext80_add(xa, ext80_negate(m0)))),
                              ext80_halve(ext80_add(xb, ext80_negate(m0))));
    return ext80_to_double(ext80_add(m0, t), false);
}

}  // namespace tnx_traj::mst::detail
