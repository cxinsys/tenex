// Slingshot smoothing spline (df = 5).
//
// Portable emulation of finite x87 double-extended (binary80) arithmetic for the
// extended-precision reductions the smoothing spline uses (sum and mean of
// finite values, the reductions extended_sum and extended_mean of curve/curve_reductions.h restricted
// to finite operands). Follows the IEEE 754-2019 rounding rules (round to nearest, ties
// to even, 64-bit significand). Only finite operands occur in the smoothing spline; the
// exponent is kept in a 32-bit integer, so no binary80 overflow or underflow can occur
// for the sums and quotients used here (all of them stay far inside the binary80
// range). The same code runs on the host and on the device.
#pragma once

#include "../../portable_int128.h"
#include "spline_arith.h"

namespace tnx_traj {
namespace spline {
namespace detail {

typedef tnx_uint128 u128;

// value = (-1)^neg * sig * 2^(exp - 63); sig has bit 63 set unless the value is zero.
struct Ext80 {
    uint64_t sig;
    int32_t exp;
    uint32_t neg;
};

TNX_TRAJ_HD int clz64(uint64_t v) {
#if defined(__CUDA_ARCH__)
    return __clzll(static_cast<long long>(v));
#elif defined(_MSC_VER)
    return tnx_wide::count_leading_zeros64(v);
#else
    return __builtin_clzll(v);
#endif
}

TNX_TRAJ_HD int clz128(u128 v) {
    uint64_t hi = static_cast<uint64_t>(v >> 64);
    if (hi != 0) return clz64(hi);
    return 64 + clz64(static_cast<uint64_t>(v));
}

TNX_TRAJ_HD Ext80 ext_zero(uint32_t neg) {
    Ext80 r;
    r.sig = 0;
    r.exp = 0;
    r.neg = neg;
    return r;
}

TNX_TRAJ_HD bool ext_is_zero(const Ext80& a) { return a.sig == 0; }

// Exact conversion of a finite binary64 value.
TNX_TRAJ_HD Ext80 ext_from_double(double d) {
    uint64_t u = to_bits(d);
    uint32_t neg = static_cast<uint32_t>(u >> 63);
    int e = static_cast<int>((u >> 52) & 0x7ff);
    uint64_t f = u & 0x000fffffffffffffULL;
    Ext80 r;
    r.neg = neg;
    if (e == 0) {
        if (f == 0) return ext_zero(neg);
        int lz = clz64(f);
        r.sig = f << lz;
        r.exp = -1011 - lz;
        return r;
    }
    r.sig = (f | 0x0010000000000000ULL) << 11;
    r.exp = e - 1023;
    return r;
}

// Exact conversion of a non-negative integer.
TNX_TRAJ_HD Ext80 ext_from_u64(uint64_t n) {
    if (n == 0) return ext_zero(0);
    int lz = clz64(n);
    Ext80 r;
    r.neg = 0;
    r.sig = n << lz;
    r.exp = 63 - lz;
    return r;
}

// Rounds sign * m * 2^e (m != 0) to a 64-bit significand, nearest even.
TNX_TRAJ_HD Ext80 ext_round_pack(uint32_t neg, int32_t e, u128 m) {
    int p = 127 - clz128(m);
    Ext80 r;
    r.neg = neg;
    if (p <= 63) {
        r.sig = static_cast<uint64_t>(m) << (63 - p);
        r.exp = e + p;
        return r;
    }
    int s = p - 63;  // 1..64 bits are dropped
    uint64_t sig = static_cast<uint64_t>(m >> s);
    u128 one = 1;
    u128 rem = m & ((one << s) - 1);
    u128 half = one << (s - 1);
    int32_t ex = e + p;
    if (rem > half || (rem == half && (sig & 1ULL))) {
        sig += 1;
        if (sig == 0) {
            sig = 0x8000000000000000ULL;
            ex += 1;
        }
    }
    r.sig = sig;
    r.exp = ex;
    return r;
}

TNX_TRAJ_HD Ext80 ext_neg(Ext80 a) {
    a.neg ^= 1u;
    return a;
}

// Correctly rounded binary80 sum a + b.
TNX_TRAJ_HD Ext80 ext_add(const Ext80& a, const Ext80& b) {
    bool az = ext_is_zero(a);
    bool bz = ext_is_zero(b);
    if (az && bz) return ext_zero(a.neg & b.neg);
    if (az) return b;
    if (bz) return a;
    bool a_big = (a.exp > b.exp) || (a.exp == b.exp && a.sig >= b.sig);
    const Ext80& big = a_big ? a : b;
    const Ext80& small = a_big ? b : a;
    int64_t d = static_cast<int64_t>(big.exp) - static_cast<int64_t>(small.exp);
    u128 mb = static_cast<u128>(big.sig) << 62;
    u128 ms = static_cast<u128>(small.sig) << 62;
    if (d > 0) {
        if (d < 126) {
            u128 one = 1;
            u128 lost = ms & ((one << d) - 1);
            ms >>= d;
            if (lost != 0) ms |= 1;  // sticky (at least two bits below the round bit)
        } else {
            ms = 1;
        }
    }
    u128 m;
    if (big.neg == small.neg) {
        m = mb + ms;
    } else {
        m = mb - ms;
        if (m == 0) return ext_zero(0);
    }
    return ext_round_pack(big.neg, big.exp - 125, m);
}

TNX_TRAJ_HD Ext80 ext_sub(const Ext80& a, const Ext80& b) { return ext_add(a, ext_neg(b)); }

// Correctly rounded binary80 quotient a / b, b != 0.
TNX_TRAJ_HD Ext80 ext_div(const Ext80& a, const Ext80& b) {
    uint32_t neg = a.neg ^ b.neg;
    if (ext_is_zero(a)) return ext_zero(neg);
    u128 rem = a.sig;
    u128 den = b.sig;
    int32_t adj = 0;
    if (rem < den) {
        rem <<= 1;
        adj = -1;
    }
    uint64_t q = 0;
    // 66 quotient bits: q < 2^66 does not fit 64 bits, so keep the top 64 in q and
    // the last two in q_low.
    uint32_t q_low = 0;
    for (int i = 0; i < 66; ++i) {
        uint32_t bit = 0;
        if (rem >= den) {
            rem -= den;
            bit = 1;
        }
        if (i < 64) {
            q = (q << 1) | bit;
        } else {
            q_low = (q_low << 1) | bit;
        }
        rem <<= 1;
    }
    u128 m = (static_cast<u128>(q) << 3) | (static_cast<u128>(q_low) << 1) | (rem != 0 ? 1u : 0u);
    // m ~ (a.sig/b.sig) * 2^(65 + 1 - adj') : value = m * 2^(a.exp - b.exp + adj - 66)
    return ext_round_pack(neg, a.exp - b.exp + adj - 66, m);
}

// Ordinary round-to-nearest-even conversion to binary64 (gradual underflow).
TNX_TRAJ_HD double ext_to_double(const Ext80& a) {
    uint64_t sign = static_cast<uint64_t>(a.neg) << 63;
    if (ext_is_zero(a)) return from_bits(sign);
    int32_t e = a.exp;
    if (e > 1023) return from_bits(sign | 0x7ff0000000000000ULL);
    if (e >= -1022) {
        uint64_t mant = a.sig >> 11;
        uint64_t rem = a.sig & 0x7ffULL;
        if (rem > 0x400ULL || (rem == 0x400ULL && (mant & 1ULL))) {
            mant += 1;
            if (mant == (1ULL << 53)) {
                mant = 1ULL << 52;
                e += 1;
                if (e > 1023) return from_bits(sign | 0x7ff0000000000000ULL);
            }
        }
        uint64_t biased = static_cast<uint64_t>(e + 1023);
        return from_bits(sign | (biased << 52) | (mant & 0x000fffffffffffffULL));
    }
    int32_t s = -1011 - e;  // >= 12
    if (s > 64) return from_bits(sign);
    u128 one = 1;
    u128 sig = a.sig;
    uint64_t mant = static_cast<uint64_t>(sig >> s);
    u128 rem = sig & ((one << s) - 1);
    u128 half = one << (s - 1);
    if (rem > half || (rem == half && (mant & 1ULL))) mant += 1;
    return from_bits(sign | mant);  // mant == 2^52 encodes the smallest normal
}

// Conversion for sums: a total above the largest finite binary64 value gives +inf
// (below its negative, -inf), even where rounding would give DBL_MAX, as the reference
// sums do.
TNX_TRAJ_HD double ext_to_double_sum(const Ext80& a) {
    if (!ext_is_zero(a)) {
        if (a.exp > 1023 || (a.exp == 1023 && a.sig > 0xfffffffffffff800ULL)) {
            uint64_t sign = static_cast<uint64_t>(a.neg) << 63;
            return from_bits(sign | 0x7ff0000000000000ULL);
        }
    }
    return ext_to_double(a);
}

// Ext-sum of finite binary64 values: binary80 accumulation from +0 in the order of
// add(), one rounding to binary64 by ext_to_double_sum.
struct ExtAccumulator {
    Ext80 acc;
    TNX_TRAJ_HD ExtAccumulator() : acc(ext_zero(0)) {}
    TNX_TRAJ_HD void add(double t) { acc = ext_add(acc, ext_from_double(t)); }
    TNX_TRAJ_HD double result_sum() const { return ext_to_double_sum(acc); }
};

// Ext-sum of a single finite term: +0 + t is t exactly, and +0 for t = +-0. Identical to
// ExtAccumulator with one add (used as a fast path).
TNX_TRAJ_HD double ext_sum_single(double t) { return (t == 0.0) ? 0.0 : t; }

// Two-pass binary80 mean of n >= 1 finite binary64 values. get(i) returns element i.
template <class Getter>
TNX_TRAJ_HD double ext_mean(int64_t n, Getter get) {
    Ext80 nn = ext_from_u64(static_cast<uint64_t>(n));
    Ext80 s = ext_zero(0);
    for (int64_t i = 0; i < n; ++i) s = ext_add(s, ext_from_double(get(i)));
    double conv_s = ext_to_double(s);
    if (is_finite(conv_s)) {
        Ext80 m0 = ext_div(s, nn);
        if (!is_finite(ext_to_double(m0))) return ext_to_double(m0);
        Ext80 t = ext_zero(0);
        for (int64_t i = 0; i < n; ++i) t = ext_add(t, ext_sub(ext_from_double(get(i)), m0));
        return ext_to_double(ext_add(m0, ext_div(t, nn)));
    }
    double dn = static_cast<double>(n);
    Ext80 m0 = ext_zero(0);
    for (int64_t i = 0; i < n; ++i) m0 = ext_add(m0, ext_from_double(div_rn(get(i), dn)));
    if (!is_finite(ext_to_double(m0))) return ext_to_double(m0);
    Ext80 t = ext_zero(0);
    for (int64_t i = 0; i < n; ++i) t = ext_add(t, ext_div(ext_sub(ext_from_double(get(i)), m0), nn));
    return ext_to_double(ext_add(m0, t));
}

}  // namespace detail
}  // namespace spline
}  // namespace tnx_traj
