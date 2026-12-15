// The standardized values of the multivariate histogram TE as the correctly rounded doubles of their exact values.
//
// A series x_0 .. x_{n-1} of one cell (counts, or exponentially accumulated counts) gives L_t = log(1 + x_t), its
// within-cell standardization z_t = (L_t - mean L) / sd L (population sd; 0 for a series without variation) and the
// change F_t = (L_{t+tau} - L_t) / sd L = z_{t+tau} - z_t. The exact real values are equal whenever they are equal in
// exact arithmetic (for example the zeros of every series with a single nonzero point standardize to -1/sqrt(n - 1),
// and the changes 0 -> 1 and 1 -> 3 of one cell are equal), so the quantile cuts must see equal doubles for them. This
// file returns the double nearest to the exact value (ties to even) on every path:
//   - double-double evaluation (about 104 bits) with a rigorous bound on its error, and the rounding when the bound
//     shows that the exact value and the double-double value round to the same double;
//   - an exact test of a zero deviation (z_t = 0 exactly iff (1 + x_t)^n = prod_j (1 + x_j), checked on prime
//     exponents of integer counts below kTableSize);
//   - on the host, for a series with a value that is still undecided, the same values in binary floating-point balls
//     of 256, 512, ... bits (a center and a rigorous radius at every step, any magnitude of the counts) until each value
//     rounds to one double, and an exact big-integer test of a zero deviation (standardize_exact).
// The result does not depend on the order or the precision of the steps, so the CPU and CUDA paths give the same bits.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include <algorithm>
#include <atomic>
#include <map>
#include <stdexcept>
#include <type_traits>
#include <vector>

// The 128-bit integer type of the host compiler where the code uses it: TENEX_HAS_INT128 of portable_int128.h (GCC and
// Clang on 64-bit targets; not MSVC or clang-cl). The host code here uses it only to multiply, add and shift.
// TENEX_FORCE_NO_INT128 (a define of a test build, tests/test_portable_int128.py) takes the 64-bit paths on every
// compiler, so that they are tested where the type exists.
#include "portable_int128.h"

#if defined(__CUDACC__)
#define CAN_HD __host__ __device__ __forceinline__
#define CAN_HDF __host__ __device__ inline
#else
#define CAN_HD inline
#define CAN_HDF inline
#endif

namespace histogram_te {
namespace canonical {

// Integers below this count take their logarithm and prime factors from tables.
constexpr int kTableSize = 1 << 16;

struct DD {
    double hi, lo;
};

// ---------------------------------------------------------------- double-double arithmetic (error-free transforms)
CAN_HD DD two_sum(double a, double b) {
    const double s = a + b;
    const double bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}
CAN_HD DD fast_two_sum(double a, double b) {
    const double s = a + b;
    return {s, b - (s - a)};
}
CAN_HD DD two_prod(double a, double b) {
    const double p = a * b;
    return {p, fma(a, b, -p)};
}
CAN_HD DD dd_add(DD a, DD b) {
    const DD s = two_sum(a.hi, b.hi);
    const DD t = two_sum(a.lo, b.lo);
    DD r = fast_two_sum(s.hi, s.lo + t.hi);
    return fast_two_sum(r.hi, r.lo + t.lo);
}
CAN_HD DD dd_neg(DD a) { return {-a.hi, -a.lo}; }
CAN_HD DD dd_sub(DD a, DD b) { return dd_add(a, dd_neg(b)); }
CAN_HD DD dd_mul(DD a, DD b) {
    const DD p = two_prod(a.hi, b.hi);
    return fast_two_sum(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}
CAN_HD DD dd_mul_d(DD a, double b) {
    const DD p = two_prod(a.hi, b);
    return fast_two_sum(p.hi, p.lo + a.lo * b);
}
CAN_HD DD dd_div(DD a, DD b) {
    const double q1 = a.hi / b.hi;
    DD r = dd_sub(a, dd_mul_d(b, q1));
    const double q2 = r.hi / b.hi;
    r = dd_sub(r, dd_mul_d(b, q2));
    const double q3 = r.hi / b.hi;
    return dd_add(fast_two_sum(q1, q2), DD{q3, 0.0});
}
CAN_HD DD dd_sqrt(DD a) {
    if (!(a.hi > 0.0)) return {0.0, 0.0};
    const double x = sqrt(a.hi);
    const DD r = dd_sub(a, two_prod(x, x));
    return fast_two_sum(x, r.hi / (2.0 * x));
}

// Relative error of one double-double operation above (at most about 2^-104; 2^-100 is the bound used).
constexpr double kOp = 0x1p-100;

// ln 2 and 1 / (2 i + 1), i = 0 .. kSeries - 1, as double-doubles (the nearest double and the nearest double to the
// rest).
constexpr int kSeries = 26;
#define HTE_CANONICAL_COEFFICIENTS                                                                                   \
    {0x1.0000000000000p+0, 0x0.0p+0}, {0x1.5555555555555p-2, 0x1.5555555555555p-56},                                  \
    {0x1.999999999999ap-3, -0x1.999999999999ap-57}, {0x1.2492492492492p-3, 0x1.2492492492492p-57},                    \
    {0x1.c71c71c71c71cp-4, 0x1.c71c71c71c71cp-58}, {0x1.745d1745d1746p-4, -0x1.745d1745d1746p-59},                   \
    {0x1.3b13b13b13b14p-4, -0x1.3b13b13b13b14p-58}, {0x1.1111111111111p-4, 0x1.1111111111111p-60},                   \
    {0x1.e1e1e1e1e1e1ep-5, 0x1.e1e1e1e1e1e1ep-61}, {0x1.af286bca1af28p-5, 0x1.af286bca1af28p-59},                    \
    {0x1.8618618618618p-5, 0x1.8618618618618p-59}, {0x1.642c8590b2164p-5, 0x1.642c8590b2164p-60},                    \
    {0x1.47ae147ae147bp-5, -0x1.eb851eb851eb8p-61}, {0x1.2f684bda12f68p-5, 0x1.2f684bda12f68p-59},                   \
    {0x1.1a7b9611a7b96p-5, 0x1.1a7b9611a7b96p-61}, {0x1.0842108421084p-5, 0x1.0842108421084p-60},                    \
    {0x1.f07c1f07c1f08p-6, -0x1.f07c1f07c1f08p-61}, {0x1.d41d41d41d41dp-6, 0x1.0750750750750p-60},                   \
    {0x1.bacf914c1bad0p-6, -0x1.bacf914c1bad0p-60}, {0x1.a41a41a41a41ap-6, 0x1.0690690690690p-60},                   \
    {0x1.8f9c18f9c18fap-6, -0x1.f3831f3831f38p-61}, {0x1.7d05f417d05f4p-6, 0x1.7d05f417d05f4p-62},                   \
    {0x1.6c16c16c16c17p-6, -0x1.f49f49f49f49fp-61}, {0x1.5c9882b931057p-6, 0x1.310572620ae4cp-61},                   \
    {0x1.4e5e0a72f0539p-6, 0x1.e0a72f0539783p-60}, {0x1.4141414141414p-6, 0x1.4141414141414p-62}
constexpr DD kHostCoefficients[kSeries] = {HTE_CANONICAL_COEFFICIENTS};
#if defined(__CUDACC__)
__device__ const DD kDeviceCoefficients[kSeries] = {HTE_CANONICAL_COEFFICIENTS};
#endif
CAN_HD DD coefficient(int i) {
#if defined(__CUDA_ARCH__)
    return kDeviceCoefficients[i];
#else
    return kHostCoefficients[i];
#endif
}
constexpr DD kLn2 = {0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56};

// log(1 + x) for finite x >= 0 as a double-double: 1 + x exactly, u = y 2^k with y in [sqrt(1/2), sqrt(2)), and
// log y = 2 atanh(s), s = (y - 1) / (y + 1) (|s| <= 0.1716, the series to s^51: truncation below 2^-120).
// |error| <= kLogBound (|result| + |k| + 1) (each of the about 60 operations at most kOp relative).
constexpr double kLogBound = 0x1p-93;
CAN_HDF DD log1p_dd(double x, int& k_out) {
    const DD u = two_sum(1.0, x);
    int k = 0;
    const double m = frexp(u.hi, &k);
    const int kk = m < 0.70710678118654752440 ? k - 1 : k;
    const DD y = {ldexp(u.hi, -kk), ldexp(u.lo, -kk)};
    const DD num = two_sum(y.hi - 1.0, y.lo);
    const DD den = dd_add(y, DD{1.0, 0.0});
    const DD s = dd_div(num, den);
    const DD z = dd_mul(s, s);
    DD p = coefficient(kSeries - 1);
    for (int i = kSeries - 2; i >= 0; --i) p = dd_add(coefficient(i), dd_mul(z, p));
    k_out = kk;
    return dd_add(dd_mul_d(kLn2, double(kk)), dd_mul(dd_mul_d(s, 2.0), p));
}

// ---------------------------------------------------------------- 64-bit limbs
// a b = hi 2^64 + lo (portable: 32-bit pieces where there is no 128-bit integer type)
CAN_HD void mul64(uint64_t a, uint64_t b, uint64_t& hi, uint64_t& lo) {
#if defined(__CUDA_ARCH__)
    lo = a * b;
    hi = __umul64hi(a, b);
#elif TENEX_HAS_INT128
    const unsigned __int128 p = (unsigned __int128)a * b;
    lo = uint64_t(p);
    hi = uint64_t(p >> 64);
#else
    const uint64_t a0 = a & 0xffffffffull, a1 = a >> 32, b0 = b & 0xffffffffull, b1 = b >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffull) + (p10 & 0xffffffffull);
    lo = (mid << 32) | (p00 & 0xffffffffull);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
}
// x + y + carry_in = sum + carry_out 2^64
CAN_HD uint64_t add_carry(uint64_t x, uint64_t y, uint64_t& carry) {
    const uint64_t s = x + y;
    const uint64_t c1 = s < x ? 1ull : 0ull;
    const uint64_t t = s + carry;
    const uint64_t c2 = t < s ? 1ull : 0ull;
    carry = c1 + c2;
    return t;
}
// x - y - borrow_in = difference - borrow_out 2^64
CAN_HD uint64_t sub_borrow(uint64_t x, uint64_t y, uint64_t& borrow) {
    const uint64_t d = x - y - borrow;
    borrow = (x < y || (x == y && borrow)) ? 1ull : 0ull;
    return d;
}
// the leading zero bits of x != 0
CAN_HD int leading_zeros(uint64_t x) {
#if defined(__CUDA_ARCH__)
    return __clzll((long long)x);
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_clzll(x);
#else
    int n = 0;
    for (int step = 32; step > 0; step >>= 1)
        if (!(x >> (64 - step))) {
            n += step;
            x <<= step;
        }
    return n;
#endif
}
CAN_HD uint64_t double_bits(double x) {
#if defined(__CUDA_ARCH__)
    return uint64_t(__double_as_longlong(x));
#else
    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof bits);
    return bits;
#endif
}
CAN_HD double bits_double(uint64_t bits) {
#if defined(__CUDA_ARCH__)
    return __longlong_as_double((long long)bits);
#else
    double x = 0.0;
    std::memcpy(&x, &bits, sizeof x);
    return x;
#endif
}
// 2^k for -1022 <= k <= 1023
CAN_HD double power_of_two(int k) { return bits_double(uint64_t(k + 1023) << 52); }

// ---------------------------------------------------------------- fixed-point logs
// A log1p value L of a finite double (0 <= L < 710) as the integer round(L 2^kFixedBits) in two 64-bit limbs (the high
// limb below 2^46). The sums of a series over these integers and their squares are exact.
constexpr int kFixedBits = 100;
struct Fix {
    uint64_t lo, hi;
};

// (hi, lo) += round(v 2^kFixedBits) (ties to even) as a signed 128-bit two's complement, for a finite |v| < 2^10
CAN_HD void fixed_add(double v, uint64_t& lo, uint64_t& hi) {
    const uint64_t bits = double_bits(v);
    const int biased = int((bits >> 52) & 0x7ff);
    uint64_t m = bits & ((1ull << 52) - 1);
    if (biased == 0 && m == 0) return;
    int e = -1074;                                   // v = m 2^e
    if (biased != 0) {
        m |= 1ull << 52;
        e = biased - 1075;
    }
    const int shift = e + kFixedBits;                // v 2^kFixedBits = m 2^shift, shift <= 57
    uint64_t r_lo = 0, r_hi = 0;
    if (shift >= 0) {
        r_lo = m << shift;
        r_hi = shift == 0 ? 0 : m >> (64 - shift);
    } else if (-shift < 54) {                        // m 2^shift < 1/2 for shift <= -54
        const int r = -shift;
        const uint64_t q = m >> r, rest = m & ((1ull << r) - 1), half = 1ull << (r - 1);
        r_lo = q + ((rest > half || (rest == half && (q & 1ull))) ? 1ull : 0ull);
    }
    uint64_t c = 0;
    if (bits >> 63) {
        lo = sub_borrow(lo, r_lo, c);
        hi = sub_borrow(hi, r_hi, c);
    } else {
        lo = add_carry(lo, r_lo, c);
        hi = add_carry(hi, r_hi, c);
    }
}
// round(hi 2^kFixedBits) + round(lo 2^kFixedBits) of a log1p value (within 2^-kFixedBits of (hi + lo) 2^kFixedBits)
CAN_HD Fix fixed_of(DD l) {
    Fix f = {0, 0};
    fixed_add(l.hi, f.lo, f.hi);
    fixed_add(l.lo, f.lo, f.hi);
    return f;
}
// s1 += f and s2 += f^2 (f below 2^110, s1 three and s2 four limbs: exact for series below 2^31 values)
CAN_HD void fixed_accumulate(const Fix& f, uint64_t* s1, uint64_t* s2) {
    uint64_t c = 0;
    s1[0] = add_carry(s1[0], f.lo, c);
    s1[1] = add_carry(s1[1], f.hi, c);
    s1[2] += c;
    // f^2 = hi^2 2^128 + 2 hi lo 2^64 + lo^2
    uint64_t p1, p0, q1, q0, r1, r0;
    mul64(f.lo, f.lo, p1, p0);
    mul64(f.hi, f.lo, q1, q0);
    mul64(f.hi, f.hi, r1, r0);
    const uint64_t d1 = (q1 << 1) | (q0 >> 63), d0 = q0 << 1;      // 2 hi lo (q1 below 2^46)
    c = 0;
    const uint64_t w0 = p0;
    const uint64_t w1 = add_carry(p1, d0, c);
    const uint64_t w2 = add_carry(r0, d1, c);
    const uint64_t w3 = r1 + c;
    c = 0;
    s2[0] = add_carry(s2[0], w0, c);
    s2[1] = add_carry(s2[1], w1, c);
    s2[2] = add_carry(s2[2], w2, c);
    s2[3] = add_carry(s2[3], w3, c);
}
// +-w 2^scale (w: `limbs` 64-bit limbs) as a normalized double-double, truncated to 106 bits (relative error below
// 2^-105); the exponents stay within the normal range for the values here.
CAN_HD DD wide_to_dd(const uint64_t* w, int limbs, bool negative, int scale) {
    int top = limbs - 1;
    while (top >= 0 && w[top] == 0) --top;
    if (top < 0) return {0.0, 0.0};
    const int lz = leading_zeros(w[top]);
    auto limb = [&](int i) -> uint64_t { return i >= 0 ? w[i] : 0ull; };
    const uint64_t first = lz ? (w[top] << lz) | (limb(top - 1) >> (64 - lz)) : w[top];
    const uint64_t second = lz ? (limb(top - 1) << lz) | (limb(top - 2) >> (64 - lz)) : limb(top - 1);
    const int position = 64 * top + 63 - lz;          // of the top bit
    const uint64_t high = first >> 11, low = ((first & 0x7ffull) << 42) | (second >> 22);
    const DD r = fast_two_sum(double(int64_t(high)) * power_of_two(position - 52 + scale),
                              double(int64_t(low)) * power_of_two(position - 105 + scale));
    return negative ? DD{-r.hi, -r.lo} : r;
}

// The neighbors of a finite nonzero double (the values of nextafter toward +inf and -inf).
CAN_HD double adjacent_double(double h, bool up) {
#if defined(__CUDA_ARCH__)
    const long long bits = __double_as_longlong(h);
    return __longlong_as_double(bits + ((h > 0.0) == up ? 1 : -1));
#else
    int64_t bits = 0;
    std::memcpy(&bits, &h, sizeof bits);
    bits += (h > 0.0) == up ? 1 : -1;
    double out = 0.0;
    std::memcpy(&out, &bits, sizeof out);
    return out;
#endif
}

// The double nearest to the exact value v when |v - value| <= err shows it (value a normalized double-double): true
// with out = that double, false when a rounding boundary (a midpoint between doubles, or 0) lies within the bound.
CAN_HD bool round_checked(DD value, double err, double& out) {
    const double h = value.hi, l = value.lo;
    out = h;
    if (!(err < std::numeric_limits<double>::infinity())) return false;
    if (h == 0.0) return l == 0.0 && err == 0.0;
    const double up = adjacent_double(h, true) - h;
    const double down = h - adjacent_double(h, false);
    const double e = err * (1.0 + 0x1p-20) + fabs(l) * 0x1p-40 + 0x1p-1074;
    return (l - e > -0.5 * down) && (l + e < 0.5 * up);
}

// The error bound of a log1p value l = log1p_dd(x, k) (or its table entry): kLogBound (|l| + |k| + 1), with
// |k| <= (|l| + log sqrt 2) / log 2 (u = y 2^k, |log y| <= log sqrt 2), so at most kLogBound (2.5 |l| + 2).
CAN_HD double log_error(double l) { return kLogBound * (2.5 * fabs(l) + 2.0); }

// The integer count x (0 <= x < kTableSize - 1) of a value, or -1.
CAN_HD int small_integer(double x) {
    return x >= 0.0 && x < double(kTableSize - 1) && x == floor(x) ? int(x) : -1;
}

// Exact zero of the deviation of 1 + x_t from the mean of the log1p values of a series of integer counts below
// kTableSize - 1: (1 + x_t)^n = prod_j (1 + x_j), compared on prime exponents with the smallest-prime-factor table
// spf (spf[v] the smallest prime of v >= 2). Returns 1 for an exact zero, 0 for a nonzero deviation, -1 when a value is
// not such an integer. series.value(j) returns x_j.
template <typename Series>
CAN_HDF int exact_zero_deviation(const Series& series, int n, int t, const int* spf) {
    const int xt = small_integer(series.value(t));
    if (xt < 0) return -1;
    int primes[16], target[16], counts[16];
    int np = 0;
    for (int v = xt + 1; v > 1;) {
        const int p = spf[v];
        int e = 0;
        while (v % p == 0) {
            v /= p;
            ++e;
        }
        primes[np] = p;
        target[np] = e;
        counts[np] = 0;
        ++np;
    }
    for (int j = 0; j < n; ++j) {
        const int x = small_integer(series.value(j));
        if (x < 0) return -1;
        for (int v = x + 1; v > 1;) {
            const int p = spf[v];
            int e = 0;
            while (v % p == 0) {
                v /= p;
                ++e;
            }
            int at = -1;
            for (int i = 0; i < np; ++i)
                if (primes[i] == p) at = i;
            if (at < 0) return 0;
            counts[at] += e;
        }
    }
    for (int i = 0; i < np; ++i)
        if (int64_t(counts[i]) != int64_t(target[i]) * n) return 0;
    return 1;
}

// An integer key of a double: equal keys for equal values (+0 for -0).
CAN_HD int64_t double_key(double x) {
#if defined(__CUDA_ARCH__)
    const long long bits = __double_as_longlong(x);
#else
    int64_t bits = 0;
    std::memcpy(&bits, &x, sizeof bits);
#endif
    return bits == (std::numeric_limits<int64_t>::min)() ? 0 : int64_t(bits);
}

// The values of one series (t in [0, n)): series.key(t) an integer that is equal for equal values only,
// series.value(t) the value x_t and series.fixed_log(t) its log1p in fixed point (fixed_of of a double-double within
// log_error, from the table of integer counts, log1p_dd or precomputed values).
// standardize writes z_t (z + t z_stride, t in [0, n)) and, with F, the change F_t (F + t F_stride, t in [f0, f1),
// t + tau < n) as correctly rounded doubles. It returns false when a value is undecided (its double is then the
// double-double value rounded, and standardize_exact gives the exact one).
// The mean and the variance are those of the fixed-point logs, from their exact integer sums (one pass of integer
// work); a deviation n L_t - sum L and a difference L_{t + tau} - L_t are exact integers, and only their quotients by
// the standard deviation take double-double arithmetic (one product with its reciprocal). z_t depends on x_t only and
// F_t on (x_t, x_{t + tau}) only, so a value (a pair) equal to the one before reuses its result.
// Error bounds. E bounds |fixed log 2^-kFixedBits - exact log| over the series (log_error of the largest log, and the
// rounding to fixed point), so a deviation and a difference are within 2 E of their exact values, and the variance V_f
// of the fixed-point logs is within 4 E (sqrt(V_f) + E) of the exact variance (mean |deviation| <= sqrt(V_f)). Every
// double-double operation is within kOp of its result (a quotient by a double-double within 2 kOp), a conversion of an
// integer within 2^-105.
template <typename Series>
CAN_HDF bool standardize(const Series& series, int n, const int* spf, double* z, int64_t z_stride, double* F,
                         int64_t F_stride, int tau, int f0, int f1) {
    const int64_t first_key = series.key(0);
    bool varies = false;
    for (int t = 1; t < n && !varies; ++t) varies = series.key(t) != first_key;
    if (!varies) {
        for (int t = 0; t < n; ++t) z[t * z_stride] = 0.0;
        if (F)
            for (int t = f0; t < f1; ++t) F[t * F_stride] = 0.0;
        return true;
    }
    // the exact sums of the fixed-point logs and of their squares, and the largest high limb
    uint64_t s1[3] = {0, 0, 0}, s2[4] = {0, 0, 0, 0}, top = 0;
    for (int t = 0; t < n; ++t) {
        const Fix f = series.fixed_log(t);
        fixed_accumulate(f, s1, s2);
        top = f.hi > top ? f.hi : top;
    }
    const uint64_t un = uint64_t(n);
    const double nd = double(n);
    // W = n s2 - s1^2 = n^2 2^(2 kFixedBits) V_f (exact, five limbs)
    uint64_t w[6] = {0, 0, 0, 0, 0, 0}, square[6] = {0, 0, 0, 0, 0, 0};
    {
        uint64_t carry = 0;
        for (int i = 0; i < 4; ++i) {
            uint64_t h = 0, l = 0, c = 0;
            mul64(s2[i], un, h, l);
            w[i] = add_carry(l, carry, c);
            carry = h + c;
        }
        w[4] = carry;
        for (int i = 0; i < 3; ++i) {
            uint64_t carry_i = 0;
            for (int j = 0; j < 3; ++j) {
                uint64_t h = 0, l = 0, c = 0;
                mul64(s1[i], s1[j], h, l);
                square[i + j] = add_carry(square[i + j], l, c);
                h += c;
                c = 0;
                square[i + j] = add_carry(square[i + j], carry_i, c);
                carry_i = h + c;
            }
            for (int k = i + 3; k < 6 && carry_i; ++k) {
                uint64_t c = 0;
                square[k] = add_carry(square[k], carry_i, c);
                carry_i = c;
            }
        }
        uint64_t borrow = 0;
        for (int i = 0; i < 6; ++i) w[i] = sub_borrow(w[i], square[i], borrow);
    }
    const DD variance = dd_div(wide_to_dd(w, 6, false, -2 * kFixedBits), two_prod(nd, nd));
    const double largest = double(top + 1) * 0x1p-36;                  // at least every log of the series
    const double E = (log_error(largest) + 0x1p-100) * (1.0 + 0x1p-30);
    const double delta =
        (4.0 * E * (sqrt(variance.hi) * (1.0 + 0x1p-50) + E) + 3.0 * kOp * variance.hi) * (1.0 + 0x1p-30);
    bool certain = variance.hi > 4.0 * delta;
    // rho: relative error of sd (half that of the variance, and the root); sd_low <= the exact sd and the computed one
    const double rho = certain ? (0.5 * delta / (variance.hi - delta) + 2.0 * kOp) * (1.0 + 0x1p-30) : 1.0;
    const DD sd = dd_sqrt(variance);
    const double sd_low = sd.hi * (1.0 - rho - 0x1p-50);
    // the reciprocals of sd 2^kFixedBits (changes) and of sd n 2^kFixedBits (deviations n L_t - sum L)
    const DD inverse = dd_div(DD{1.0, 0.0}, sd);
    const DD inverse_change = {inverse.hi * 0x1p-100, inverse.lo * 0x1p-100};
    const DD inverse_deviation = dd_div(inverse_change, DD{nd, 0.0});
    // |q - exact| <= 2 E / sd_low + |q| spread for a quotient q of a deviation or a change
    const double inverse_low = certain ? (1.0 / sd_low) * (1.0 + 0x1p-40) : 0.0;
    const double base = 2.0 * E * inverse_low;
    const double spread = certain ? (rho * (sd.hi / sd_low) * 1.01 + 8.0 * kOp) * 1.01 : 0.0;
    // a deviation n L_t - sum L of at most this size may be 0 in exact arithmetic
    const double zero_limit = (2.0 * E * 1.01 + 0x1p-1000) * nd * 0x1p100;
    {
        int64_t last_key = 0;
        double last_z = 0.0;
        bool last = false;
        for (int t = 0; t < n; ++t) {
            const int64_t key = series.key(t);
            if (last && key == last_key) {
                z[t * z_stride] = last_z;
                continue;
            }
            const Fix f = series.fixed_log(t);
            // n f - s1 (three limbs, signed)
            uint64_t h0 = 0, l0 = 0, h1 = 0, l1 = 0, c = 0, borrow = 0;
            mul64(f.lo, un, h0, l0);
            mul64(f.hi, un, h1, l1);
            uint64_t d[3];
            d[0] = l0;
            d[1] = add_carry(l1, h0, c);
            d[2] = h1 + c;
            for (int i = 0; i < 3; ++i) d[i] = sub_borrow(d[i], s1[i], borrow);
            const bool negative = borrow != 0;
            if (negative) {
                uint64_t carry = 1;
                for (int i = 0; i < 3; ++i) d[i] = add_carry(~d[i], 0, carry);
            }
            const DD deviation = wide_to_dd(d, 3, negative, 0);
            const DD q = dd_mul(deviation, inverse_deviation);
            const double err = certain ? base + fabs(q.hi) * spread : std::numeric_limits<double>::infinity();
            double out = 0.0;
            if (!round_checked(q, err, out)) {
                // a deviation that the bound cannot tell from 0: exactly 0 iff the exact test says so
                if (certain && fabs(deviation.hi) <= zero_limit && exact_zero_deviation(series, n, t, spf) == 1) {
                    out = 0.0;
                } else {
                    certain = false;
                }
            }
            z[t * z_stride] = out;
            last = true;
            last_key = key;
            last_z = out;
        }
    }
    if (F) {
        int64_t last_a = 0, last_b = 0;
        double last_f = 0.0;
        bool last = false;
        for (int t = f0; t < f1; ++t) {
            const int64_t a = series.key(t), b = series.key(t + tau);
            if (b == a) {
                F[t * F_stride] = 0.0;
                continue;
            }
            if (last && a == last_a && b == last_b) {
                F[t * F_stride] = last_f;
                continue;
            }
            const Fix fb = series.fixed_log(t + tau), fa = series.fixed_log(t);
            uint64_t d[2], borrow = 0;
            d[0] = sub_borrow(fb.lo, fa.lo, borrow);
            d[1] = sub_borrow(fb.hi, fa.hi, borrow);
            const bool negative = borrow != 0;
            if (negative) {
                uint64_t carry = 1;
                for (int i = 0; i < 2; ++i) d[i] = add_carry(~d[i], 0, carry);
            }
            const DD q = dd_mul(wide_to_dd(d, 2, negative, 0), inverse_change);
            const double err = certain ? base + fabs(q.hi) * spread : std::numeric_limits<double>::infinity();
            double out = 0.0;
            if (!round_checked(q, err, out)) certain = false;
            F[t * F_stride] = out;
            last = true;
            last_a = a;
            last_b = b;
            last_f = out;
        }
    }
    return certain;
}

// ---------------------------------------------------------------- host: exact values of an undecided series

// Big integers for the exact test of a zero deviation and for the balls below.
using Big = std::vector<uint64_t>;   // little-endian limbs
inline Big big_mul(const Big& a, const Big& b) {
    Big r(a.size() + b.size(), 0);
    for (size_t i = 0; i < a.size(); ++i) {
        uint64_t carry = 0;
        for (size_t j = 0; j < b.size(); ++j) {
            uint64_t hi = 0, lo = 0;
            mul64(a[i], b[j], hi, lo);
            uint64_t c = 0;
            lo = add_carry(lo, r[i + j], c);
            hi += c;
            c = 0;
            lo = add_carry(lo, carry, c);
            hi += c;
            r[i + j] = lo;
            carry = hi;
        }
        r[i + b.size()] += carry;
    }
    while (r.size() > 1 && r.back() == 0) r.pop_back();
    return r;
}
inline Big big_pow(Big base, int64_t e) {
    Big r{1};
    while (e > 0) {
        if (e & 1) r = big_mul(r, base);
        e >>= 1;
        if (e) base = big_mul(base, base);
    }
    return r;
}
// 1 + x = odd * 2^shift exactly (x >= 0 finite).
inline void one_plus(double x, Big& odd, int64_t& shift) {
    int e = 0;
    const double m = frexp(x, &e);
    const uint64_t mant = x == 0.0 ? 0 : uint64_t(ldexp(m, 53));      // x = mant 2^(e - 53)
    const int64_t ex = x == 0.0 ? 0 : int64_t(e) - 53;
    // 1 + x = (2^(-ex) + mant) 2^ex for ex < 0, else 1 + mant 2^ex
    Big value;
    if (x == 0.0) {
        value = {1};
        shift = 0;
    } else if (ex >= 0) {
        // mant 2^ex + 1
        value.assign(size_t(ex / 64 + 3), 0);
        const int b = int(ex % 64);
        value[size_t(ex / 64)] = mant << b;
        value[size_t(ex / 64) + 1] = b ? mant >> (64 - b) : 0;
        uint64_t carry = 1;
        for (size_t i = 0; i < value.size() && carry; ++i) {
            uint64_t c = 0;
            value[i] = add_carry(value[i], carry, c);
            carry = c;
        }
        shift = 0;
    } else {
        const int64_t s = -ex;
        value.assign(size_t(s / 64 + 2), 0);
        value[size_t(s / 64)] |= 1ull << (s % 64);
        uint64_t carry = mant;
        for (size_t i = 0; i < value.size() && carry; ++i) {
            uint64_t c = 0;
            value[i] = add_carry(value[i], carry, c);
            carry = c;
        }
        shift = -s;
    }
    while (value.size() > 1 && value.back() == 0) value.pop_back();
    // remove the factors 2 into the shift
    while (!(value.size() == 1 && value[0] == 1) && (value[0] & 1ull) == 0) {
        for (size_t i = 0; i < value.size(); ++i) {
            value[i] = (value[i] >> 1) | (i + 1 < value.size() ? value[i + 1] << 63 : 0);
        }
        while (value.size() > 1 && value.back() == 0) value.pop_back();
        ++shift;
    }
    odd = value;
}

// ---------------------------------------------------------------- magnitudes (little-endian limbs, 0 = no limbs)
inline void mag_trim(Big& a) {
    while (!a.empty() && a.back() == 0) a.pop_back();
}
inline int64_t mag_bits(const Big& a) {
    for (size_t i = a.size(); i > 0; --i)
        if (a[i - 1]) return 64 * int64_t(i - 1) + (64 - leading_zeros(a[i - 1]));
    return 0;
}
inline bool mag_bit(const Big& a, int64_t i) {
    return i >= 0 && size_t(i / 64) < a.size() && ((a[size_t(i / 64)] >> (i % 64)) & 1ull);
}
inline Big mag_shift_left(const Big& a, int64_t s) {
    if (mag_bits(a) == 0) return Big();
    const size_t words = size_t(s / 64);
    const int bits = int(s % 64);
    Big r(a.size() + words + 1, 0);
    for (size_t i = 0; i < a.size(); ++i) {
        r[i + words] |= a[i] << bits;
        if (bits) r[i + words + 1] |= a[i] >> (64 - bits);
    }
    mag_trim(r);
    return r;
}
// floor(a / 2^s); lost is set when a nonzero bit is dropped
inline Big mag_shift_right(const Big& a, int64_t s, bool& lost) {
    lost = false;
    const int64_t n = mag_bits(a);
    if (s <= 0) return mag_shift_left(a, -s);
    if (s >= n) {
        lost = n > 0;
        return Big();
    }
    for (int64_t i = 0; i < s && !lost; ++i) lost = mag_bit(a, i);
    const size_t words = size_t(s / 64);
    const int bits = int(s % 64);
    Big r(a.size() - words, 0);
    for (size_t i = words; i < a.size(); ++i) {
        r[i - words] = a[i] >> bits;
        if (bits && i + 1 < a.size()) r[i - words] |= a[i + 1] << (64 - bits);
    }
    mag_trim(r);
    return r;
}
inline int mag_compare(const Big& a, const Big& b) {
    const int64_t na = mag_bits(a), nb = mag_bits(b);
    if (na != nb) return na < nb ? -1 : 1;
    for (size_t i = size_t((na + 63) / 64); i > 0; --i) {
        const uint64_t x = i - 1 < a.size() ? a[i - 1] : 0, y = i - 1 < b.size() ? b[i - 1] : 0;
        if (x != y) return x < y ? -1 : 1;
    }
    return 0;
}
inline Big mag_add(const Big& a, const Big& b) {
    Big r(std::max(a.size(), b.size()) + 1, 0);
    uint64_t carry = 0;
    for (size_t i = 0; i < r.size(); ++i)
        r[i] = add_carry(i < a.size() ? a[i] : 0, i < b.size() ? b[i] : 0, carry);
    mag_trim(r);
    return r;
}
inline Big mag_sub(const Big& a, const Big& b) {          // a >= b
    Big r(a.size(), 0);
    uint64_t borrow = 0;
    for (size_t i = 0; i < a.size(); ++i) r[i] = sub_borrow(a[i], i < b.size() ? b[i] : 0, borrow);
    mag_trim(r);
    return r;
}
inline Big mag_mul(const Big& a, const Big& b) {
    if (mag_bits(a) == 0 || mag_bits(b) == 0) return Big();
    Big r(a.size() + b.size() + 1, 0);
    for (size_t i = 0; i < a.size(); ++i) {
        uint64_t carry = 0;
        for (size_t j = 0; j < b.size(); ++j) {
            uint64_t hi = 0, lo = 0, c = 0;
            mul64(a[i], b[j], hi, lo);
            lo = add_carry(lo, r[i + j], c);
            hi += c;
            c = 0;
            lo = add_carry(lo, carry, c);
            r[i + j] = lo;
            carry = hi + c;
        }
        for (size_t k = i + b.size(); carry; ++k) {
            uint64_t c = 0;
            r[k] = add_carry(r[k], carry, c);
            carry = c;
        }
    }
    mag_trim(r);
    return r;
}
inline Big mag_mul_small(const Big& a, uint64_t m) {
    Big r(a.size() + 1, 0);
    uint64_t carry = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint64_t hi = 0, lo = 0, c = 0;
        mul64(a[i], m, hi, lo);
        r[i] = add_carry(lo, carry, c);
        carry = hi + c;
    }
    r[a.size()] = carry;
    mag_trim(r);
    return r;
}
// floor(a / d) for 1 <= d < 2^32; remainder_nonzero is set when the division is not exact
inline Big mag_div_small(const Big& a, uint64_t d, bool& remainder_nonzero) {
    Big r(a.size(), 0);
    uint64_t rem = 0;
    for (size_t i = a.size(); i > 0; --i) {
        uint64_t q = 0;
        for (int half = 1; half >= 0; --half) {
            const uint64_t cur = (rem << 32) | ((a[i - 1] >> (32 * half)) & 0xffffffffull);
            q = (q << 32) | (cur / d);
            rem = cur % d;
        }
        r[i - 1] = q;
    }
    remainder_nonzero = rem != 0;
    mag_trim(r);
    return r;
}
// floor(a / b) for b > 0 (bit by bit); remainder_nonzero is set when the division is not exact
inline Big mag_div(const Big& a, const Big& b, bool& remainder_nonzero) {
    const int64_t n = mag_bits(a);
    Big q((size_t(n) + 63) / 64 + 1, 0), r;
    for (int64_t i = n - 1; i >= 0; --i) {
        r = mag_shift_left(r, 1);
        if (mag_bit(a, i)) {
            if (r.empty()) r.push_back(0);
            r[0] |= 1ull;
        }
        if (mag_compare(r, b) >= 0) {
            r = mag_sub(r, b);
            q[size_t(i / 64)] |= 1ull << (i % 64);
        }
    }
    mag_trim(q);
    remainder_nonzero = mag_bits(r) != 0;
    return q;
}
// floor(sqrt(a)) (two bits at a time); remainder_nonzero is set when a is not a square
inline Big mag_isqrt(const Big& a, bool& remainder_nonzero) {
    const int64_t n = mag_bits(a);
    Big root, rem;
    for (int64_t i = (n + 1) / 2 - 1; i >= 0; --i) {
        rem = mag_shift_left(rem, 2);
        const uint64_t two = (mag_bit(a, 2 * i + 1) ? 2ull : 0ull) | (mag_bit(a, 2 * i) ? 1ull : 0ull);
        if (two) rem = mag_add(rem, Big{two});
        Big trial = mag_shift_left(root, 2);
        trial = mag_add(trial, Big{1});
        root = mag_shift_left(root, 1);
        if (mag_compare(rem, trial) >= 0) {
            rem = mag_sub(rem, trial);
            root = mag_add(root, Big{1});
        }
    }
    remainder_nonzero = mag_bits(rem) != 0;
    return root;
}

// ---------------------------------------------------------------- balls
// An upper bound m 2^e of an error (m below 2^32; m = 0: no error). The operations round up, so a radius bounds the sum
// of the errors it collects (an addition of radii adds them, it does not double the larger one).
constexpr int kRadiusBits = 32;
struct Radius {
    uint64_t m = 0;
    int64_t e = 0;
};
inline Radius radius_normal(uint64_t m, int64_t e) {        // m 2^e rounded up to a mantissa below 2^kRadiusBits
    if (m == 0) return {};
    while (m >= (1ull << kRadiusBits)) {
        m = (m >> 1) + (m & 1ull);
        ++e;
    }
    return {m, e};
}
inline Radius radius_power(int64_t x) { return {1, x}; }   // 2^x
inline Radius radius_add(Radius a, Radius b) {
    if (a.m == 0) return b;
    if (b.m == 0) return a;
    if (a.e < b.e) std::swap(a, b);
    const int64_t s = a.e - b.e;
    // b < 2^(b.e + 32) <= 2^a.e (one unit of a) when s >= 32
    return s <= 31 ? radius_normal((a.m << s) + b.m, b.e) : radius_normal(a.m + 1, a.e);
}
inline Radius radius_mul(Radius a, Radius b) {
    if (a.m == 0 || b.m == 0) return {};
    return radius_normal(a.m * b.m, a.e + b.e);
}
inline Radius radius_scale(Radius a, int64_t k) {           // times 2^k
    if (a.m) a.e += k;
    return a;
}

// A value within the radius r of the center (-1)^negative m 2^e. Every operation returns a ball that holds its result
// for every value of its argument balls: the center is computed exactly and rounded toward zero to `bits` bits (the
// rounding, below one unit of the last place kept, joins the radius), and the radius bounds the propagated radii of the
// arguments.
constexpr int64_t kExact = std::numeric_limits<int64_t>::min() / 4;
constexpr int64_t kNoRounding = std::numeric_limits<int64_t>::max() / 4;
struct Ball {
    bool negative = false;
    Big m;
    int64_t e = 0;
    Radius r;
};
inline bool ball_zero_center(const Ball& a) { return mag_bits(a.m) == 0; }
inline bool ball_exact(const Ball& a) { return a.r.m == 0; }
// |center| < 2^top (kExact for a zero center)
inline int64_t ball_top(const Ball& a) { return ball_zero_center(a) ? kExact : mag_bits(a.m) + a.e; }
// radius < 2^top (kExact for an exact ball)
inline int64_t radius_top(const Radius& r) { return r.m ? (64 - leading_zeros(r.m)) + r.e : kExact; }
// |value| < 2^bound for every value of the ball
inline int64_t ball_bound(const Ball& a) { return std::max(ball_top(a), radius_top(a.r)) + 1; }
// an upper bound of |center|
inline Radius magnitude_bound(const Ball& a) {
    const int64_t n = mag_bits(a.m);
    if (n == 0) return {};
    const int64_t shift = std::max<int64_t>(0, n - kRadiusBits);
    bool lost = false;
    const Big top = mag_shift_right(a.m, shift, lost);
    return radius_normal(top[0] + (lost ? 1ull : 0ull), a.e + shift);
}
inline void ball_round(Ball& a, int64_t bits) {
    const int64_t n = mag_bits(a.m);
    if (n <= bits) return;
    bool lost = false;
    a.m = mag_shift_right(a.m, n - bits, lost);
    a.e += n - bits;
    if (lost) a.r = radius_add(a.r, radius_power(a.e));
}
inline Ball ball_of(double x) {           // exact
    Ball a;
    if (x == 0.0) return a;
    const uint64_t raw = double_bits(x);
    a.negative = (raw >> 63) != 0;
    const int biased = int((raw >> 52) & 0x7ff);
    uint64_t mant = raw & ((1ull << 52) - 1);
    if (biased) mant |= 1ull << 52;
    a.m = Big{mant};
    a.e = biased ? biased - 1075 : -1074;
    mag_trim(a.m);
    return a;
}
inline Ball ball_negate(Ball a) {
    if (!ball_zero_center(a)) a.negative = !a.negative;
    return a;
}
inline Ball ball_add(const Ball& a, const Ball& b, int64_t bits) {
    if (ball_zero_center(b)) {
        Ball r = a;
        r.r = radius_add(a.r, b.r);
        ball_round(r, bits);
        return r;
    }
    if (ball_zero_center(a)) return ball_add(b, a, bits);
    // an argument far below the last place kept of the other joins the radius (no long shifts)
    if (bits < kNoRounding) {
        if (ball_top(b) < ball_top(a) - bits - 2) {
            Ball r = a;
            r.r = radius_add(radius_add(a.r, b.r), magnitude_bound(b));
            ball_round(r, bits);
            return r;
        }
        if (ball_top(a) < ball_top(b) - bits - 2) return ball_add(b, a, bits);
    }
    const int64_t e = std::min(a.e, b.e);
    const Big ma = mag_shift_left(a.m, a.e - e), mb = mag_shift_left(b.m, b.e - e);
    Ball r;
    r.e = e;
    if (a.negative == b.negative) {
        r.m = mag_add(ma, mb);
        r.negative = a.negative;
    } else if (mag_compare(ma, mb) >= 0) {
        r.m = mag_sub(ma, mb);
        r.negative = a.negative;
    } else {
        r.m = mag_sub(mb, ma);
        r.negative = b.negative;
    }
    if (ball_zero_center(r)) r.negative = false;
    r.r = radius_add(a.r, b.r);
    ball_round(r, bits);
    return r;
}
inline Ball ball_sub(const Ball& a, const Ball& b, int64_t bits) { return ball_add(a, ball_negate(b), bits); }
inline Ball ball_mul(const Ball& a, const Ball& b, int64_t bits) {
    Ball r;
    if ((ball_zero_center(a) && ball_exact(a)) || (ball_zero_center(b) && ball_exact(b))) return r;   // exact 0
    r.m = mag_mul(a.m, b.m);
    r.e = a.e + b.e;
    r.negative = !ball_zero_center(r) && (a.negative != b.negative);
    // |ab - c_a c_b| <= (|c_a| + r_a) r_b + |c_b| r_a
    r.r = radius_add(radius_mul(radius_add(magnitude_bound(a), a.r), b.r), radius_mul(magnitude_bound(b), a.r));
    ball_round(r, bits);
    return r;
}
// times the integer k (exact center; |k| < 2^31)
inline Ball ball_mul_int(const Ball& a, int64_t k) {
    Ball r;
    const uint64_t magnitude = uint64_t(k < 0 ? -k : k);
    r.m = mag_mul_small(a.m, magnitude);
    r.e = a.e;
    r.negative = !ball_zero_center(r) && (a.negative != (k < 0));
    r.r = radius_mul(a.r, Radius{magnitude, 0});
    return r;
}
// divided by the integer 1 <= d < 2^32
inline Ball ball_div_int(const Ball& a, uint64_t d, int64_t bits) {
    Ball r;
    const int floor_log = 63 - leading_zeros(d);
    r.r = radius_scale(a.r, -floor_log);                    // r_a / d <= r_a 2^-floor(log2 d)
    if (ball_zero_center(a)) return r;
    const int64_t s = std::max<int64_t>(0, bits + 2 - (mag_bits(a.m) - floor_log));
    bool inexact = false;
    r.m = mag_div_small(mag_shift_left(a.m, s), d, inexact);
    r.e = a.e - s;
    r.negative = !ball_zero_center(r) && a.negative;
    if (inexact) r.r = radius_add(r.r, radius_power(r.e));
    ball_round(r, bits);
    return r;
}
// |c| > 8 times the radius (so every value of the ball has the sign of the center and at least half its magnitude)
inline bool ball_away_from_zero(const Ball& a) {
    return !ball_zero_center(a) && (ball_exact(a) || ball_top(a) - 1 > radius_top(a.r) + 2);
}
// 1 / b for a ball away from zero
inline Ball ball_reciprocal(const Ball& b, int64_t bits) {
    const int64_t n = mag_bits(b.m);
    const int64_t shift = bits + n + 2;
    bool inexact = false;
    Big one{1};
    Ball r;
    r.m = mag_div(mag_shift_left(one, shift), b.m, inexact);
    r.e = -shift - b.e;
    r.negative = b.negative;
    // |1/b - 1/c| <= r_b / (|c| (|c| - r_b)) <= r_b 2^(-2 L + 1) with |c| >= 2^L, L = top - 1, and r_b <= |c| / 2
    const int64_t low = ball_top(b) - 1;
    r.r = radius_scale(b.r, -2 * low + 1);
    if (inexact) r.r = radius_add(r.r, radius_power(r.e));
    ball_round(r, bits);
    return r;
}
// sqrt(a) for a positive ball away from zero
inline Ball ball_sqrt(const Ball& a, int64_t bits) {
    int64_t s = std::max<int64_t>(0, 2 * bits + 4 - mag_bits(a.m));
    if (((a.e - s) % 2 + 2) % 2 != 0) ++s;
    bool inexact = false;
    Ball r;
    r.m = mag_isqrt(mag_shift_left(a.m, s), inexact);
    r.e = (a.e - s) / 2;
    // |sqrt(a) - sqrt(c)| <= r_a / sqrt(c) <= r_a 2^-floor(L / 2), c >= 2^L, L = top - 1 (values of a at least c / 2:
    // sqrt(a) + sqrt(c) >= sqrt(c))
    const int64_t low = ball_top(a) - 1;
    const int64_t half = low >= 0 ? low / 2 : -((-low + 1) / 2);
    r.r = radius_scale(a.r, -half);
    if (inexact) r.r = radius_add(r.r, radius_power(r.e));
    ball_round(r, bits);
    return r;
}
// 2 atanh(s) = 2 sum_j s^(2j+1) / (2j+1) for a ball with |s| < 2^bound_s <= 1/2: the tail from term j is at most
// sum_{i >= j} |s|^(2i+1) <= 2 |s|^(2j+1) <= 2^(bound_s (2j+1) + 1); the terms are added until the tail is below
// 2^(bound_s - bits - 8)
inline Ball ball_two_atanh(const Ball& s, int64_t bits) {
    if (ball_zero_center(s) && ball_exact(s)) return Ball();
    const Ball s2 = ball_mul(s, s, bits);
    const int64_t bound_s = std::min<int64_t>(ball_bound(s), -1);   // the callers pass |s| < 1/4
    Ball term = s, sum = s;
    const int64_t target = ball_bound(s) - bits - 8;
    for (int64_t j = 1;; ++j) {
        const int64_t tail = bound_s * (2 * j + 1) + 1;
        if (tail < target) {
            sum.r = radius_add(sum.r, radius_power(tail));
            break;
        }
        term = ball_mul(term, s2, bits);
        sum = ball_add(sum, ball_div_int(term, uint64_t(2 * j + 1), bits), bits);
    }
    sum.e += 1;
    sum.r = radius_scale(sum.r, 1);
    return sum;
}
// log 2 = 2 log(4/3) + log(9/8) = 2 (2 atanh(1/7)) + 2 atanh(1/17)
inline Ball ball_ln2(int64_t bits) {
    const Ball four_thirds = ball_two_atanh(ball_div_int(ball_of(1.0), 7, bits + 8), bits + 8);
    const Ball nine_eighths = ball_two_atanh(ball_div_int(ball_of(1.0), 17, bits + 8), bits + 8);
    return ball_add(ball_mul_int(four_thirds, 2), nine_eighths, bits);
}
// log(1 + x) for a finite x >= 0: 1 + x = y 2^k exactly with y in [sqrt(1/2), sqrt(2)], log y = 2 atanh((y-1)/(y+1))
inline Ball ball_log1p(double x, int64_t bits, const Ball& ln2) {
    if (x == 0.0) return Ball();
    const Ball v = ball_add(ball_of(1.0), ball_of(x), kNoRounding);
    // y = v 2^-k with y below sqrt(2) (the leading bits of v decide it)
    const int64_t top = ball_top(v);
    bool lost = false;
    const Big lead = mag_shift_right(v.m, std::max<int64_t>(0, mag_bits(v.m) - 53), lost);
    const double leading = std::ldexp(double(lead.empty() ? 0 : lead[0]), -int(std::min<int64_t>(53, mag_bits(v.m)) - 1));
    const int64_t k = leading >= 1.4142135623730951 ? top : top - 1;
    Ball y = v;
    y.e -= k;
    const Ball num = ball_sub(y, ball_of(1.0), kNoRounding), den = ball_add(y, ball_of(1.0), kNoRounding);
    const Ball s = ball_mul(num, ball_reciprocal(den, bits + 8), bits + 8);
    const Ball log_y = ball_two_atanh(s, bits);
    return ball_add(ball_mul_int(ln2, k), log_y, bits);
}
// The double nearest to every value of the ball (ties to even), when the ball lies strictly inside the rounding interval
// of one nonzero double (an exact center decides itself, a tie to the even neighbor).
inline bool ball_round_double(const Ball& a, double& out) {
    if (ball_zero_center(a)) return false;
    // A ball within [-2^-1075, 2^-1075] that does not hold 0: every value rounds to the zero of its sign (2^-1075,
    // half the smallest subnormal, is a tie that rounds to the even 0). |center| + radius is formed exactly.
    if (ball_top(a) <= -1075 && (ball_exact(a) || radius_top(a.r) < ball_top(a) - 1)) {
        Ball upper = a;
        upper.negative = false;
        upper.r = Radius();
        if (!ball_exact(a)) {
            Ball radius;
            radius.m = Big{a.r.m};
            radius.e = a.r.e;
            upper = ball_add(upper, radius, kNoRounding);
        }
        const int64_t upper_top = ball_top(upper);
        bool power_of_two = mag_bits(upper.m) > 0;
        for (int64_t i = 0; i + 1 < mag_bits(upper.m) && power_of_two; ++i) power_of_two = !mag_bit(upper.m, i);
        if (upper_top <= -1075 || (upper_top == -1074 && power_of_two)) {
            out = a.negative ? -0.0 : 0.0;
            return true;
        }
    }
    const int64_t top = ball_top(a);
    if (top > 1024) return false;
    const int64_t grid = std::max<int64_t>(top - 53, -1074);
    // the center as a multiple of 2^grid, rounded to nearest, ties to even
    Big q;
    if (a.e >= grid) {
        q = mag_shift_left(a.m, a.e - grid);
    } else {
        const int64_t s = grid - a.e;
        bool lost = false;
        q = mag_shift_right(a.m, s, lost);
        const bool guard = mag_bit(a.m, s - 1);
        bool sticky = false;
        for (int64_t i = 0; i < s - 1 && !sticky; ++i) sticky = mag_bit(a.m, i);
        if (guard && (sticky || mag_bit(q, 0))) q = mag_add(q, Big{1});
    }
    const double magnitude = std::ldexp(double(q.empty() ? 0 : q[0]), int(grid));
    const double d = a.negative ? -magnitude : magnitude;
    if (ball_exact(a)) {
        out = d;
        return true;
    }
    if (d == 0.0 || !std::isfinite(d)) return false;
    // the rounding interval of d: (d - down / 2, d + up / 2), its ends exact balls
    const double up = adjacent_double(d, true), down = adjacent_double(d, false);
    Ball upper = ball_add(ball_of(d), ball_of(up), kNoRounding), lower = ball_add(ball_of(d), ball_of(down), kNoRounding);
    upper.e -= 1;
    lower.e -= 1;
    Ball radius;
    radius.m = Big{a.r.m};
    radius.e = a.r.e;
    Ball center = a;
    center.r = Radius();
    const Ball high = ball_sub(ball_add(center, radius, kNoRounding), upper, kNoRounding);
    const Ball low = ball_sub(ball_sub(center, radius, kNoRounding), lower, kNoRounding);
    const bool below_upper = !ball_zero_center(high) && high.negative;
    const bool above_lower = !ball_zero_center(low) && !low.negative;
    if (!(below_upper && above_lower)) return false;
    out = d;
    return true;
}

// The series for which standardize_exact needed balls of more than 16,384 bits: a count for the whole process (tests).
inline std::atomic<int64_t>& deep_series() {
    static std::atomic<int64_t> count{0};
    return count;
}

// The exact values of a series (as standardize) on the host, for a series with a value that standardize cannot round:
// the logs, mean, variance, standard deviation and every z and change in balls of 256, 512, ... bits, until every value
// rounds to one double; a deviation whose ball holds 0 is decided by the exact test of a zero deviation. Values of any
// magnitude (tiny, subnormal, or above 2^64) are exact balls of their doubles. x holds the n values.
//
// Every value written is the double nearest its exact value (ties to even): a value is taken only from a ball that
// rounds to one double as a whole, or from the exact zero test. A ball misses a decision only when the exact value is a
// rounding boundary (a midpoint between doubles; 0 and the interval below 2^-1075 are decided above) or lies within
// about 2^-bits of one, and the balls double until a decision. If no ball of 2^16 bits decides (minutes of work; each
// doubling costs about 7 times more), the call stops with an error rather than return a value without a proof. Exact
// boundaries cannot occur when n < 2^27 and the ratios (1 + x_t) / (1 + x_s) generate a multiplicative group of rank 1
// or 2 (z: deviation / sd with the variance over n):
//   rank 1: every ratio is g^(k_t - k_s) for one rational g, with integers |k_t - k_s| < 2^12 (the numerator and the
//           denominator of a ratio of two values 1 + x are below 2^2150). Then z_t^2 = n (n k_t - K)^2 / S and
//           change^2 = n^3 (k_(t+tau) - k_t)^2 / S with the integers K = sum k_s and S = sum (n k_s - K)^2. A z equal
//           to M / 2^j with M odd and j >= 1 gives M^2 S = N 2^(2j), so M^2 divides N <= n^3 2^24 < 2^105, while a
//           midpoint between doubles needs M >= 2^53 (and |z| >= 1 / (n 2^12) is far above the subnormals).
//   rank 2: with y = (log g1, log g2) for a basis g1, g2, a z (or change) equal to a boundary b is a quadratic form
//           F(y) = d_t(y)^2 - b^2 sum_s d_s(y)^2 / n with rational coefficients equal to 0. The deviations d_s span
//           both directions, so the sum has rank 2 and F is not identically 0; F(y) = 0 would make log g1 / log g2
//           algebraic, which the Gelfond-Schneider theorem excludes (g1, g2 multiplicatively independent rationals).
// For rank 3 or more an exact boundary would be an algebraic relation among logarithms of rationals that Schanuel's
// conjecture excludes. Within 2^16 bits a value can stay undecided only within about 2^-65,000 of a boundary.
inline void standardize_exact(const std::vector<double>& x, double* z, int64_t z_stride, double* F, int64_t F_stride,
                              int tau, int f0, int f1) {
    const int n = int(x.size());
    // a series without variation: every z and change is 0
    if (std::all_of(x.begin(), x.end(), [&](double v) { return v == x[0]; })) {
        for (int t = 0; t < n; ++t) z[t * z_stride] = 0.0;
        if (F)
            for (int t = f0; t < f1; ++t) F[t * F_stride] = 0.0;
        return;
    }
    // the exact test of a zero deviation: (1 + x_t)^n = prod_j (1 + x_j), on odd big integers and powers of 2
    Big product{1};
    int64_t product_shift = 0;
    bool product_ready = false;
    std::map<double, int> zero_of;
    auto exactly_zero = [&](double value) {
        auto found = zero_of.find(value);
        if (found != zero_of.end()) return found->second == 1;
        if (!product_ready) {
            for (int i = 0; i < n; ++i) {
                Big odd;
                int64_t shift = 0;
                one_plus(x[i], odd, shift);
                product = big_mul(product, odd);
                product_shift += shift;
            }
            product_ready = true;
        }
        Big odd;
        int64_t shift = 0;
        one_plus(value, odd, shift);
        const bool zero = big_pow(odd, n) == product && shift * n == product_shift;
        zero_of[value] = zero ? 1 : 0;
        return zero;
    };
    constexpr int64_t kDeepBits = int64_t(1) << 14;
    constexpr int64_t kMostBits = int64_t(1) << 16;
    std::vector<double> zs(n), fs(size_t(std::max(0, f1 - f0)));
    for (int64_t bits = 256;; bits *= 2) {
        const bool last = bits >= kMostBits;
        if (bits == 2 * kDeepBits) deep_series().fetch_add(1);
        const int64_t work = bits + 64;
        const Ball ln2 = ball_ln2(work);
        std::map<double, Ball> logs;
        for (double v : x)
            if (!logs.count(v)) logs.emplace(v, ball_log1p(v, work, ln2));
        Ball sum;
        for (int t = 0; t < n; ++t) sum = ball_add(sum, logs.at(x[t]), work);
        const Ball mean = ball_div_int(sum, uint64_t(n), work);
        std::map<double, Ball> deviations;
        Ball squares;
        for (int t = 0; t < n; ++t) {
            auto found = deviations.find(x[t]);
            if (found == deviations.end())
                found = deviations.emplace(x[t], ball_sub(logs.at(x[t]), mean, work)).first;
            squares = ball_add(squares, ball_mul(found->second, found->second, work), work);
        }
        const Ball variance = ball_div_int(squares, uint64_t(n), work);
        Ball sd;
        if (ball_away_from_zero(variance) && !variance.negative) sd = ball_sqrt(variance, work);
        if (!ball_away_from_zero(sd)) {
            // (a series that varies has a positive variance, which a larger precision separates from 0)
            if (!last) continue;
            throw std::runtime_error("histogram TE: the variance of a series that varies stayed within a ball of 0 at "
                                     "2^16 bits");
        }
        const Ball inverse = ball_reciprocal(sd, work);
        bool decided = true;
        std::map<double, double> z_of;
        for (int t = 0; t < n && decided; ++t) {
            auto known = z_of.find(x[t]);
            if (known != z_of.end()) {
                zs[t] = known->second;
                continue;
            }
            const Ball& deviation = deviations.at(x[t]);
            const Ball q = ball_mul(deviation, inverse, work);
            double out = 0.0;
            if (!ball_round_double(q, out)) {
                // |c| <= r implies 2^(top - 1) <= |c| <= r < 2^radius_top
                const bool holds_zero = ball_zero_center(deviation) ||
                    (!ball_exact(deviation) && ball_top(deviation) <= radius_top(deviation.r));
                if (holds_zero && exactly_zero(x[t])) {
                    out = 0.0;
                } else {
                    decided = false;
                    break;
                }
            }
            zs[t] = out;
            z_of[x[t]] = out;
        }
        if (decided && F) {
            for (int t = f0; t < f1 && decided; ++t) {
                if (x[t + tau] == x[t]) {
                    fs[size_t(t - f0)] = 0.0;
                    continue;
                }
                const Ball q = ball_mul(ball_sub(logs.at(x[t + tau]), logs.at(x[t]), work), inverse, work);
                double out = 0.0;
                if (!ball_round_double(q, out)) {
                    decided = false;
                    break;
                }
                fs[size_t(t - f0)] = out;
            }
        }
        if (decided) {
            for (int t = 0; t < n; ++t) z[t * z_stride] = zs[t];
            if (F)
                for (int t = f0; t < f1; ++t) F[t * F_stride] = fs[size_t(t - f0)];
            return;
        }
        if (last)
            throw std::runtime_error("histogram TE: a standardized value lies within 2^-65,000 of a rounding boundary "
                                     "of double (no ball of 2^16 bits decides it)");
    }
}

// The smallest prime factor of every integer below kTableSize (0 and 1: 0) and the fixed-point log1p of the integers
// below kTableSize, computed once.
inline const std::vector<int>& smallest_prime_factors() {
    static const std::vector<int> table = [] {
        std::vector<int> spf(kTableSize, 0);
        for (int i = 2; i < kTableSize; ++i)
            if (spf[i] == 0)
                for (int j = i; j < kTableSize; j += i)
                    if (spf[j] == 0) spf[j] = i;
        return spf;
    }();
    return table;
}
inline const std::vector<Fix>& fixed_log_table() {
    static const std::vector<Fix> table = [] {
        std::vector<Fix> values(kTableSize);
        for (int i = 0; i < kTableSize; ++i) {
            int k = 0;
            values[i] = fixed_of(log1p_dd(double(i), k));
        }
        return values;
    }();
    return table;
}

}  // namespace canonical
}  // namespace histogram_te
