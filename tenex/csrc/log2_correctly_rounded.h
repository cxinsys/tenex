#pragma once

// Correctly rounded log2 of a float64 from IEEE basic operations only, so that the
// value is the same on every CPU, compiler and C library (the TE and TRACE of the
// CPU extension). Compile without contraction of multiply-adds (-ffp-contract=off,
// /fp:strict): the double-double steps below rely on separately rounded products
// and sums, and use no fused multiply-add.
//
// log2(x) = e + log2(m), x = m 2^e with m in [1, 2). The interval of m is split
// into 128 cells by the leading 7 bits of the fraction; r_i is the float64 nearest
// to 1 / (center of cell i) and T_i = -log2(r_i) is a double-double constant. Then
// y = m r_i - 1, |y| < 2^-7.9, is exact as a double-double (Dekker's product), and
// log2(x) = e + T_i + log1p(y) / ln 2. Near 1 (|x - 1| < 2^-7) the value is
// log1p(x - 1) / ln 2 with the exact difference x - 1, so the result keeps its
// relative accuracy where it is small.
//
// Fast step: y - y^2 / 2 in double-double, the remaining terms of log1p in
// float64; the relative error of the result is below 2^-64. When an interval of
// half-width 2^-62 |result| around the double-double value contains no rounding
// boundary, the rounded value is returned. Otherwise the accurate step evaluates
// all terms of log1p (up to y^17) in double-double (relative error below 2^-98)
// and rounds; only inputs whose log2 lies within 2^-98 relative of a midpoint
// between two floats could round differently from the exact value. The tables
// are computed once with the accurate double-double series of atanh, so they
// are the same everywhere as well.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
#error "log2_correctly_rounded.h needs IEEE arithmetic: compile without -ffast-math and /fp:fast, with -ffp-contract=off or /fp:strict"
#endif

#if defined(_MSC_VER)
#define TNX_LOG2_INLINE __forceinline
#define TNX_LOG2_NOINLINE __declspec(noinline)
#else
#define TNX_LOG2_INLINE inline __attribute__((always_inline))
#define TNX_LOG2_NOINLINE __attribute__((noinline))
#endif

namespace tnx_log2 {

// The compiler shows no macro for the contraction of multiply-adds, so the compiled code is tested:
// (1 + 2^-30)(1 - 2^-30) = 1 - 2^-60 rounds to 1, and the sum with -1 is 0 when the product and the sum
// are rounded one after the other, and -2^-60 when they are fused. The second function is compiled as the
// forms below that may use fused multiply-add instructions are.
TNX_LOG2_NOINLINE inline double product_then_sum(double a, double b, double c) { return a * b + c; }
#if defined(__GNUC__) && defined(__x86_64__) && !defined(_WIN32) && !defined(TNX_DISABLE_X86_SIMD)
__attribute__((target("fma"), noinline)) inline double product_then_sum_fused_target(double a, double b, double c) {
    return a * b + c;
}
#endif

// True when this unit was compiled without contraction. A module that includes this header calls it once
// when it is loaded and refuses to load otherwise.
inline bool rounds_products_separately() {
    volatile double a = 1.0 + std::ldexp(1.0, -30);
    volatile double b = 1.0 - std::ldexp(1.0, -30);
    volatile double c = -1.0;
    bool separate = product_then_sum(a, b, c) == 0.0;
#if defined(__GNUC__) && defined(__x86_64__) && !defined(_WIN32) && !defined(TNX_DISABLE_X86_SIMD)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("fma")) separate = separate && product_then_sum_fused_target(a, b, c) == 0.0;
#endif
    return separate;
}

struct DD {
    double hi;
    double lo;
};

inline DD two_sum(double a, double b) {
    const double s = a + b;
    const double bb = s - a;
    const double e = (a - (s - bb)) + (b - bb);
    return {s, e};
}

inline DD fast_two_sum(double a, double b) {   // |a| >= |b| or a == 0
    const double s = a + b;
    const double e = b - (s - a);
    return {s, e};
}

inline void veltkamp_split(double a, double& high, double& low) {
    const double c = 134217729.0 * a;   // 2^27 + 1
    high = c - (c - a);
    low = a - high;
}

inline DD two_prod(double a, double b) {
    const double p = a * b;
    double ah, al, bh, bl;
    veltkamp_split(a, ah, al);
    veltkamp_split(b, bh, bl);
    const double e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    return {p, e};
}

inline DD dd_add(DD a, DD b) {
    DD s = two_sum(a.hi, b.hi);
    const DD t = two_sum(a.lo, b.lo);
    s.lo = s.lo + t.hi;
    s = fast_two_sum(s.hi, s.lo);
    s.lo = s.lo + t.lo;
    return fast_two_sum(s.hi, s.lo);
}

inline DD dd_add_d(DD a, double b) {
    DD s = two_sum(a.hi, b);
    s.lo = s.lo + a.lo;
    return fast_two_sum(s.hi, s.lo);
}

inline DD dd_mul(DD a, DD b) {
    DD p = two_prod(a.hi, b.hi);
    p.lo = p.lo + (a.hi * b.lo + a.lo * b.hi);
    return fast_two_sum(p.hi, p.lo);
}

inline DD dd_mul_d(DD a, double b) {
    DD p = two_prod(a.hi, b);
    p.lo = p.lo + a.lo * b;
    return fast_two_sum(p.hi, p.lo);
}

inline DD dd_div(DD a, DD b) {
    const double q1 = a.hi / b.hi;
    DD r = dd_add(a, dd_mul_d(b, -q1));
    const double q2 = r.hi / b.hi;
    r = dd_add(r, dd_mul_d(b, -q2));
    const double q3 = r.hi / b.hi;
    return dd_add_d(fast_two_sum(q1, q2), q3);
}

// 1 / ln 2 and ln 2 as double-doubles.
constexpr DD kInvLn2{0x1.71547652b82fep+0, 0x1.777d0ffda0d24p-56};
constexpr DD kLn2{0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56};

constexpr int kCells = 128;
constexpr int kSeriesTerms = 17;   // log1p(y) = sum_{k=1}^{17} (-1)^(k+1) y^k / k, |y| < 2^-7

constexpr int kFastTerms = 12;   // the float64 terms y^k / k of the fast step, k = 3 .. 12

struct Tables {
    double r[kCells];
    DD t[kCells];                 // -log2(r_i)
    DD inverse[kSeriesTerms + 1]; // 1 / k
    double fast[kFastTerms + 1];  // (-1)^(k+1) / (k ln 2), k = 3 .. 12
    Tables();
};

// log1p(y) for a double-double |y| < 2^-7, every term in double-double.
inline DD log1p_accurate(DD y, const Tables& tables) {
    DD s{0.0, 0.0};
    for (int k = kSeriesTerms; k >= 1; --k) {
        DD c = tables.inverse[k];
        if ((k & 1) == 0) c = {-c.hi, -c.lo};
        s = dd_add(dd_mul(s, y), c);
    }
    return dd_mul(s, y);
}

// ln(z) for z in [0.5, 1], 2 atanh((z - 1) / (z + 1)) in double-double (table set-up only).
inline DD log_table_entry(double z, const DD* inverse_odd, int terms) {
    const DD num{z - 1.0, 0.0};
    const DD den = two_sum(z, 1.0);
    const DD s = dd_div(num, den);
    const DD s2 = dd_mul(s, s);
    DD sum{0.0, 0.0};
    for (int k = terms - 1; k >= 0; --k) sum = dd_add(dd_mul(sum, s2), inverse_odd[k]);   // 1 / (2k + 1)
    const DD atanh = dd_mul(sum, s);
    return {2.0 * atanh.hi, 2.0 * atanh.lo};
}

inline Tables::Tables() {
    inverse[0] = {0.0, 0.0};
    for (int k = 1; k <= kSeriesTerms; ++k) inverse[k] = dd_div(DD{1.0, 0.0}, DD{static_cast<double>(k), 0.0});
    constexpr int kOdd = 40;   // s^2 <= 1/9: (1/9)^40 < 2^-126
    DD inverse_odd[kOdd];
    for (int k = 0; k < kOdd; ++k) inverse_odd[k] = dd_div(DD{1.0, 0.0}, DD{static_cast<double>(2 * k + 1), 0.0});
    for (int i = 0; i < kCells; ++i) {
        const double center = 1.0 + (static_cast<double>(i) + 0.5) / kCells;
        r[i] = 1.0 / center;
        const DD ln = log_table_entry(r[i], inverse_odd, kOdd);
        const DD log2r = dd_mul(ln, kInvLn2);
        t[i] = {-log2r.hi, -log2r.lo};
    }
    for (int k = 0; k <= kFastTerms; ++k) fast[k] = 0.0;
    for (int k = 3; k <= kFastTerms; ++k) {
        const DD c = dd_mul(inverse[k], kInvLn2);
        fast[k] = (k & 1) ? c.hi : -c.hi;
    }
}

inline const Tables& tables() {
    static const Tables instance;
    return instance;
}

inline uint64_t bits_of(double x) {
    uint64_t b;
    std::memcpy(&b, &x, sizeof b);
    return b;
}

inline double from_bits(uint64_t b) {
    double x;
    std::memcpy(&x, &b, sizeof x);
    return x;
}

// Whether every real number within `error` of hi + lo rounds to hi (hi = fl(hi + lo), hi != 0, finite).
inline bool rounds_to_hi(double hi, double lo, double error) {
    const uint64_t b = bits_of(hi);
    const double toward_zero = from_bits(b - 1);
    const double away = from_bits(b + 1);
    double half_up, half_down;   // half gaps above and below hi (in value)
    if (hi > 0) {
        half_up = (away - hi) * 0.5;
        half_down = (hi - toward_zero) * 0.5;
    } else {
        half_up = (toward_zero - hi) * 0.5;
        half_down = (hi - away) * 0.5;
    }
    return lo + error < half_up && lo - error > -half_down;
}

// The double-double value of log2(x) - scale for a positive normal x that is not a power of two, with a fast
// (accurate = false) or accurate log1p; `scale_error` is set to the relative error bound of that step. A subnormal
// input enters as x 2^scale (scale = 54), which is normal and exact.
inline DD log2_dd(double x, bool accurate, double& scale_error, int scale = 0) {
    const Tables& tab = tables();
    const double distance = x - 1.0;
    if (distance > -0x1p-7 && distance < 0x1p-7) {
        // x - 1 is exact (x in [0.5, 2]); log2(x) = log1p(x - 1) / ln 2
        const DD y{distance, 0.0};
        DD l;
        if (accurate) {
            l = log1p_accurate(y, tab);
            scale_error = 0x1p-98;
        } else {
            const double v = distance;
            // log1p(v) = v - v^2/2 + v^3 P(v), P(v) = 1/3 - v/4 + ... (terms to v^14: |v|^15/15 < 2^-108)
            double p = 0.0;
            for (int k = 17; k >= 3; --k) {
                const double c = ((k & 1) ? 1.0 : -1.0) * tab.inverse[k].hi;
                p = p * v + c;
            }
            const DD v2 = two_prod(v, v);
            const DD a = dd_add(y, DD{-0.5 * v2.hi, -0.5 * v2.lo});
            const double cube = v2.hi * v;
            l = dd_add_d(a, cube * p);
            scale_error = 0x1p-64;
        }
        return dd_mul(l, kInvLn2);
    }
    const uint64_t b = bits_of(x);
    const int e = static_cast<int>((b >> 52) & 0x7FF) - 1023;
    const uint64_t fraction = b & 0xFFFFFFFFFFFFFULL;
    const double m = from_bits(fraction | 0x3FF0000000000000ULL);   // [1, 2)
    const int cell = static_cast<int>(fraction >> 45);               // leading 7 bits
    const DD product = two_prod(m, tab.r[cell]);
    const DD y = two_sum(product.hi - 1.0, product.lo);              // product.hi - 1 is exact
    DD l;
    if (accurate) {
        l = log1p_accurate(y, tab);
        scale_error = 0x1p-98;
    } else {
        const double v = y.hi;
        double p = 0.0;
        for (int k = 12; k >= 3; --k) {   // |v| < 2^-7.9: |v|^12 / 12 < 2^-97 relative to v^3
            const double c = ((k & 1) ? 1.0 : -1.0) * tab.inverse[k].hi;
            p = p * v + c;
        }
        // v - v^2/2 with the low part of y: y - (y^2)/2 to double-double accuracy
        const DD v2 = dd_mul(y, y);
        const DD a = dd_add(y, DD{-0.5 * v2.hi, -0.5 * v2.lo});
        const double cube = v2.hi * v;
        l = dd_add_d(a, cube * p);
        scale_error = 0x1p-64;
    }
    const DD log2m = dd_add(dd_mul(l, kInvLn2), tab.t[cell]);
    return dd_add_d(log2m, static_cast<double>(e - scale));
}

// log2(1 + y) - (y / ln 2 - y^2 / (2 ln 2)) for |y| < 2^-7: y^3 (c3 + c4 y + ... + c12 y^9) in float64, the
// polynomial by Estrin's scheme (a fixed order of operations).
inline double cubic_tail(double y, const Tables& tab) {
    const double* c = tab.fast;
    const double y2 = y * y;
    const double y4 = y2 * y2;
    const double a = (c[3] + c[4] * y) + y2 * (c[5] + c[6] * y);
    const double b = (c[7] + c[8] * y) + y2 * (c[9] + c[10] * y);
    const double d = c[11] + c[12] * y;
    const double p = a + y4 * (b + y4 * d);
    return (y2 * y) * p;
}

// Exact product a b = p + e: Dekker's product, or with a fused multiply-add (the same exact value).
template <bool kFused>
TNX_LOG2_INLINE DD exact_product(double a, double b) {
    if constexpr (kFused) {
        const double p = a * b;
        return {p, std::fma(a, b, -p)};
    } else {
        return two_prod(a, b);
    }
}

template <bool kFused>
TNX_LOG2_INLINE double log2_correctly_rounded_impl(double x) {
    uint64_t b = bits_of(x);
    uint64_t exponent = (b >> 52) & 0x7FF;
    if (!(x > 0.0) || exponent == 0x7FF) return std::log2(x);   // not a positive finite number
    // A subnormal x: x 2^54 is normal and exact, and log2(x) = log2(x 2^54) - 54 with the exponent lowered by 54.
    int scale = 0;
    if (exponent == 0) {
        x *= 0x1p54;
        b = bits_of(x);
        exponent = (b >> 52) & 0x7FF;
        scale = 54;
    }
    if ((b & 0xFFFFFFFFFFFFFULL) == 0) return static_cast<double>(static_cast<int>(exponent) - 1023 - scale);
    const Tables& tab = tables();
    // Fast step: log2(x) = h + low with a relative error below 2^-68 (the products y / ln 2 and y^2 / (2 ln 2)
    // and the sums of the leading parts are exact double-doubles; the cubic and lower terms are float64).
    const double half_inv_ln2_hi = -0.5 * kInvLn2.hi;
    const double half_inv_ln2_lo = -0.5 * kInvLn2.lo;
    double h, low;
    const double distance = x - 1.0;   // exact for x in [0.5, 2]
    if (distance > -0x1p-7 && distance < 0x1p-7) {
        const double y = distance;
        const DD p1 = exact_product<kFused>(y, kInvLn2.hi);
        const DD q = exact_product<kFused>(y, y);
        const DD p2 = exact_product<kFused>(q.hi, half_inv_ln2_hi);
        const double tail = y * kInvLn2.lo + (q.lo * half_inv_ln2_hi + q.hi * half_inv_ln2_lo) + cubic_tail(y, tab);
        const DD s = two_sum(p1.hi, p2.hi);
        h = s.hi;
        low = s.lo + (p1.lo + (p2.lo + tail));
    } else {
        const int e = static_cast<int>(exponent) - 1023 - scale;
        const uint64_t fraction = b & 0xFFFFFFFFFFFFFULL;
        const double m = from_bits(fraction | 0x3FF0000000000000ULL);   // [1, 2)
        const int cell = static_cast<int>(fraction >> 45);
        const DD product = exact_product<kFused>(m, tab.r[cell]);
        const DD y = two_sum(product.hi - 1.0, product.lo);               // product.hi - 1 is exact
        const DD p1 = exact_product<kFused>(y.hi, kInvLn2.hi);
        const DD q = exact_product<kFused>(y.hi, y.hi);
        const DD p2 = exact_product<kFused>(q.hi, half_inv_ln2_hi);
        const double tail = (y.hi * kInvLn2.lo + y.lo * kInvLn2.hi) +
                            ((q.lo + 2.0 * y.hi * y.lo) * half_inv_ln2_hi + q.hi * half_inv_ln2_lo) +
                            cubic_tail(y.hi, tab);
        const DD s0 = two_sum(static_cast<double>(e), tab.t[cell].hi);
        const DD s1 = two_sum(s0.hi, p1.hi);
        const DD s2 = two_sum(s1.hi, p2.hi);
        h = s2.hi;
        low = s2.lo + (s1.lo + (s0.lo + (tab.t[cell].lo + (p1.lo + (p2.lo + tail)))));
    }
    // Ziv's test: every value within 2^-62 |h| of h + low rounds to the same float64.
    const double error = 0x1p-62 * std::fabs(h);
    const double below = h + (low - error);
    const double above = h + (low + error);
    if (below == above) return below;
    double relative = 0.0;
    const DD v = log2_dd(x, true, relative, scale);
    return v.hi;
}

inline double log2_correctly_rounded_dekker(double x) { return log2_correctly_rounded_impl<false>(x); }

#if defined(__GNUC__) && defined(__x86_64__) && !defined(_WIN32) && !defined(TNX_DISABLE_X86_SIMD)
__attribute__((target("fma"))) inline double log2_correctly_rounded_fused(double x) {
    return log2_correctly_rounded_impl<true>(x);
}
#endif

using Log2Function = double (*)(double);

// The fused version on CPUs with FMA (x86-64), Dekker's products elsewhere: the products are exact either way,
// so both return the same value for every input.
inline Log2Function log2_correctly_rounded_function() {
#if defined(__GNUC__) && defined(__x86_64__) && !defined(_WIN32) && !defined(TNX_DISABLE_X86_SIMD)
    static const Log2Function chosen = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("fma") ? &log2_correctly_rounded_fused : &log2_correctly_rounded_dekker;
    }();
    return chosen;
#else
    return &log2_correctly_rounded_dekker;
#endif
}

inline double log2_correctly_rounded(double x) { return log2_correctly_rounded_function()(x); }

// log2_correctly_rounded of count values (out may alias x). On x86-64 CPUs with AVX-512 (eight values at a time,
// on AMD CPUs) or with AVX2 and FMA (four values at a time), the lanes run the fast step of log2_correctly_rounded_impl with the
// same operations in the same order on every lane (exact products by fused multiply-add, both branches evaluated
// and the one of the lane kept), so every value that passes Ziv's test equals the scalar result; the other values
// (and inputs that are not positive normal numbers) are computed by the scalar function. The results equal
// log2_correctly_rounded value by value, whichever of the three forms the CPU selects.
#if defined(__GNUC__) && defined(__x86_64__) && !defined(_WIN32) && !defined(TNX_DISABLE_X86_SIMD)
}  // namespace tnx_log2
#include <immintrin.h>
namespace tnx_log2 {

__attribute__((target("avx2,fma"))) inline void two_sum_v(__m256d a, __m256d b, __m256d& s, __m256d& e) {
    s = _mm256_add_pd(a, b);
    const __m256d bb = _mm256_sub_pd(s, a);
    e = _mm256_add_pd(_mm256_sub_pd(a, _mm256_sub_pd(s, bb)), _mm256_sub_pd(b, bb));
}

__attribute__((target("avx2,fma"))) inline void exact_product_v(__m256d a, __m256d b, __m256d& p, __m256d& e) {
    p = _mm256_mul_pd(a, b);
    e = _mm256_fmadd_pd(a, b, _mm256_sub_pd(_mm256_setzero_pd(), p));
}

__attribute__((target("avx2,fma"))) inline __m256d cubic_tail_v(__m256d y, const Tables& tab) {
    const double* c = tab.fast;
#define TNX_K(v) _mm256_set1_pd(v)
    const __m256d y2 = _mm256_mul_pd(y, y);
    const __m256d y4 = _mm256_mul_pd(y2, y2);
    const __m256d a = _mm256_add_pd(_mm256_add_pd(TNX_K(c[3]), _mm256_mul_pd(TNX_K(c[4]), y)),
                                    _mm256_mul_pd(y2, _mm256_add_pd(TNX_K(c[5]), _mm256_mul_pd(TNX_K(c[6]), y))));
    const __m256d b = _mm256_add_pd(_mm256_add_pd(TNX_K(c[7]), _mm256_mul_pd(TNX_K(c[8]), y)),
                                    _mm256_mul_pd(y2, _mm256_add_pd(TNX_K(c[9]), _mm256_mul_pd(TNX_K(c[10]), y))));
    const __m256d d = _mm256_add_pd(TNX_K(c[11]), _mm256_mul_pd(TNX_K(c[12]), y));
    const __m256d p = _mm256_add_pd(a, _mm256_mul_pd(y4, _mm256_add_pd(b, _mm256_mul_pd(y4, d))));
    return _mm256_mul_pd(_mm256_mul_pd(y2, y), p);
#undef TNX_K
}

__attribute__((target("avx2,fma"))) inline void log2_correctly_rounded_avx2(const double* x, double* out,
                                                                           int64_t count) {
    const Tables& tab = tables();
    const __m256d inv_hi = _mm256_set1_pd(kInvLn2.hi), inv_lo = _mm256_set1_pd(kInvLn2.lo);
    const __m256d half_hi = _mm256_set1_pd(-0.5 * kInvLn2.hi), half_lo = _mm256_set1_pd(-0.5 * kInvLn2.lo);
    const __m256d one = _mm256_set1_pd(1.0), two = _mm256_set1_pd(2.0);
    const __m256d near_lo = _mm256_set1_pd(-0x1p-7), near_hi = _mm256_set1_pd(0x1p-7);
    const __m256d ziv = _mm256_set1_pd(0x1p-62);
    const __m256d sign = _mm256_set1_pd(-0.0);
    const __m256i fraction_mask = _mm256_set1_epi64x(0xFFFFFFFFFFFFFLL);
    const __m256i exponent_mask = _mm256_set1_epi64x(0x7FF);
    const __m256i one_bits = _mm256_set1_epi64x(0x3FF0000000000000LL);
    const __m256i magic_bits = _mm256_set1_epi64x(0x4330000000000000LL);   // 2^52
    const __m256d magic = _mm256_set1_pd(0x1p52), bias = _mm256_set1_pd(1023.0);
    for (int64_t i = 0; i < count; i += 4) {
        // the last group of fewer than four values is padded with 2 (a power of two, never stored)
        const int64_t lanes = std::min<int64_t>(4, count - i);
        alignas(32) double input[4];
        __m256d v;
        if (lanes == 4) {
            v = _mm256_loadu_pd(x + i);
        } else {
            for (int64_t lane = 0; lane < 4; ++lane) input[lane] = lane < lanes ? x[i + lane] : 2.0;
            v = _mm256_load_pd(input);
        }
        const __m256i bits = _mm256_castpd_si256(v);
        const __m256i exponent = _mm256_and_si256(_mm256_srli_epi64(bits, 52), exponent_mask);
        const __m256i fraction = _mm256_and_si256(bits, fraction_mask);
        // lanes for the scalar function: not a positive normal number
        const __m256d positive = _mm256_cmp_pd(v, _mm256_setzero_pd(), _CMP_GT_OQ);
        const __m256i bad_exponent = _mm256_or_si256(_mm256_cmpeq_epi64(exponent, _mm256_setzero_si256()),
                                                     _mm256_cmpeq_epi64(exponent, exponent_mask));
        const __m256d scalar_lanes = _mm256_or_pd(_mm256_andnot_pd(positive, _mm256_castsi256_pd(_mm256_set1_epi64x(-1))),
                                                  _mm256_castsi256_pd(bad_exponent));
        const __m256d power_of_two = _mm256_castsi256_pd(_mm256_cmpeq_epi64(fraction, _mm256_setzero_si256()));
        // e as float64: the biased exponent placed in the mantissa of 2^52, minus 2^52, minus 1023 (exact)
        const __m256d e = _mm256_sub_pd(_mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(exponent, magic_bits)),
                                                      magic), bias);
        // near 1
        const __m256d distance = _mm256_sub_pd(v, one);
        const __m256d near = _mm256_and_pd(_mm256_cmp_pd(distance, near_lo, _CMP_GT_OQ),
                                           _mm256_cmp_pd(distance, near_hi, _CMP_LT_OQ));
        __m256d h_near, low_near;
        {
            const __m256d y = distance;
            __m256d p1, p1e, q, qe, p2, p2e, s, se;
            exact_product_v(y, inv_hi, p1, p1e);
            exact_product_v(y, y, q, qe);
            exact_product_v(q, half_hi, p2, p2e);
            const __m256d tail = _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(y, inv_lo),
                              _mm256_add_pd(_mm256_mul_pd(qe, half_hi), _mm256_mul_pd(q, half_lo))),
                cubic_tail_v(y, tab));
            two_sum_v(p1, p2, s, se);
            h_near = s;
            low_near = _mm256_add_pd(se, _mm256_add_pd(p1e, _mm256_add_pd(p2e, tail)));
        }
        __m256d h_far, low_far;
        {
            const __m256d m = _mm256_castsi256_pd(_mm256_or_si256(fraction, one_bits));
            const __m256i cell = _mm256_srli_epi64(fraction, 45);
            const __m256d r = _mm256_i64gather_pd(tab.r, cell, 8);
            const __m256d t_hi = _mm256_i64gather_pd(&tab.t[0].hi, _mm256_slli_epi64(cell, 1), 8);
            const __m256d t_lo = _mm256_i64gather_pd(&tab.t[0].lo, _mm256_slli_epi64(cell, 1), 8);
            __m256d ph, pl, yh, yl, p1, p1e, q, qe, p2, p2e, s0, s0e, s1, s1e, s2, s2e;
            exact_product_v(m, r, ph, pl);
            two_sum_v(_mm256_sub_pd(ph, one), pl, yh, yl);
            exact_product_v(yh, inv_hi, p1, p1e);
            exact_product_v(yh, yh, q, qe);
            exact_product_v(q, half_hi, p2, p2e);
            const __m256d first = _mm256_add_pd(_mm256_mul_pd(yh, inv_lo), _mm256_mul_pd(yl, inv_hi));
            const __m256d second = _mm256_add_pd(
                _mm256_mul_pd(_mm256_add_pd(qe, _mm256_mul_pd(_mm256_mul_pd(two, yh), yl)), half_hi),
                _mm256_mul_pd(q, half_lo));
            const __m256d tail = _mm256_add_pd(_mm256_add_pd(first, second), cubic_tail_v(yh, tab));
            two_sum_v(e, t_hi, s0, s0e);
            two_sum_v(s0, p1, s1, s1e);
            two_sum_v(s1, p2, s2, s2e);
            h_far = s2;
            low_far = _mm256_add_pd(s2e, _mm256_add_pd(s1e, _mm256_add_pd(s0e, _mm256_add_pd(t_lo,
                          _mm256_add_pd(p1e, _mm256_add_pd(p2e, tail))))));
        }
        const __m256d h = _mm256_blendv_pd(h_far, h_near, near);
        const __m256d low = _mm256_blendv_pd(low_far, low_near, near);
        const __m256d error = _mm256_mul_pd(ziv, _mm256_andnot_pd(sign, h));
        const __m256d below = _mm256_add_pd(h, _mm256_sub_pd(low, error));
        const __m256d above = _mm256_add_pd(h, _mm256_add_pd(low, error));
        const __m256d decided = _mm256_cmp_pd(below, above, _CMP_EQ_OQ);
        const __m256d result = _mm256_blendv_pd(below, e, power_of_two);
        // lanes for the scalar function: special inputs, and undecided lanes that are not powers of two
        const __m256d all = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
        const int redo = _mm256_movemask_pd(_mm256_or_pd(scalar_lanes,
                                                         _mm256_andnot_pd(_mm256_or_pd(decided, power_of_two), all))) &
                         ((1 << lanes) - 1);
        if (redo && lanes == 4) _mm256_store_pd(input, v);   // the inputs, in case out aliases x
        if (lanes == 4) {
            _mm256_storeu_pd(out + i, result);
        } else {
            alignas(32) double values[4];
            _mm256_store_pd(values, result);
            for (int64_t lane = 0; lane < lanes; ++lane) out[i + lane] = values[lane];
        }
        if (redo) {
            for (int lane = 0; lane < 4; ++lane)
                if (redo & (1 << lane)) out[i + lane] = log2_correctly_rounded_impl<true>(input[lane]);
        }
    }
}

__attribute__((target("avx512f"))) inline void two_sum_v8(__m512d a, __m512d b, __m512d& s, __m512d& e) {
    s = _mm512_add_pd(a, b);
    const __m512d bb = _mm512_sub_pd(s, a);
    e = _mm512_add_pd(_mm512_sub_pd(a, _mm512_sub_pd(s, bb)), _mm512_sub_pd(b, bb));
}

__attribute__((target("avx512f"))) inline void exact_product_v8(__m512d a, __m512d b, __m512d& p, __m512d& e) {
    p = _mm512_mul_pd(a, b);
    e = _mm512_fmadd_pd(a, b, _mm512_sub_pd(_mm512_setzero_pd(), p));
}

__attribute__((target("avx512f"))) inline __m512d cubic_tail_v8(__m512d y, const Tables& tab) {
    const double* c = tab.fast;
#define TNX_K(v) _mm512_set1_pd(v)
    const __m512d y2 = _mm512_mul_pd(y, y);
    const __m512d y4 = _mm512_mul_pd(y2, y2);
    const __m512d a = _mm512_add_pd(_mm512_add_pd(TNX_K(c[3]), _mm512_mul_pd(TNX_K(c[4]), y)),
                                    _mm512_mul_pd(y2, _mm512_add_pd(TNX_K(c[5]), _mm512_mul_pd(TNX_K(c[6]), y))));
    const __m512d b = _mm512_add_pd(_mm512_add_pd(TNX_K(c[7]), _mm512_mul_pd(TNX_K(c[8]), y)),
                                    _mm512_mul_pd(y2, _mm512_add_pd(TNX_K(c[9]), _mm512_mul_pd(TNX_K(c[10]), y))));
    const __m512d d = _mm512_add_pd(TNX_K(c[11]), _mm512_mul_pd(TNX_K(c[12]), y));
    const __m512d p = _mm512_add_pd(a, _mm512_mul_pd(y4, _mm512_add_pd(b, _mm512_mul_pd(y4, d))));
    return _mm512_mul_pd(_mm512_mul_pd(y2, y), p);
#undef TNX_K
}

// The AVX2 form above with eight lanes: the same operations in the same order on every lane.
__attribute__((target("avx512f"))) inline void log2_correctly_rounded_avx512(const double* x, double* out,
                                                                            int64_t count) {
    const Tables& tab = tables();
    const __m512d inv_hi = _mm512_set1_pd(kInvLn2.hi), inv_lo = _mm512_set1_pd(kInvLn2.lo);
    const __m512d half_hi = _mm512_set1_pd(-0.5 * kInvLn2.hi), half_lo = _mm512_set1_pd(-0.5 * kInvLn2.lo);
    const __m512d zero = _mm512_setzero_pd(), one = _mm512_set1_pd(1.0), two = _mm512_set1_pd(2.0);
    const __m512d near_lo = _mm512_set1_pd(-0x1p-7), near_hi = _mm512_set1_pd(0x1p-7);
    const __m512d ziv = _mm512_set1_pd(0x1p-62);
    const __m512i fraction_mask = _mm512_set1_epi64(0xFFFFFFFFFFFFFLL);
    const __m512i exponent_mask = _mm512_set1_epi64(0x7FF);
    const __m512i one_bits = _mm512_set1_epi64(0x3FF0000000000000LL);
    const __m512i magic_bits = _mm512_set1_epi64(0x4330000000000000LL);   // 2^52
    const __m512i zero_bits = _mm512_setzero_si512();
    const __m512d magic = _mm512_set1_pd(0x1p52), bias = _mm512_set1_pd(1023.0);
    for (int64_t i = 0; i < count; i += 8) {
        // the last group of fewer than eight values is padded with 2 (a power of two, never stored)
        const int64_t lanes = std::min<int64_t>(8, count - i);
        const __mmask8 valid = static_cast<__mmask8>((1u << lanes) - 1);
        const __m512d v = lanes == 8 ? _mm512_loadu_pd(x + i) : _mm512_mask_loadu_pd(two, valid, x + i);
        const __m512i bits = _mm512_castpd_si512(v);
        const __m512i exponent = _mm512_and_si512(_mm512_srli_epi64(bits, 52), exponent_mask);
        const __m512i fraction = _mm512_and_si512(bits, fraction_mask);
        // lanes for the scalar function: not a positive normal number
        const __mmask8 positive = _mm512_cmp_pd_mask(v, zero, _CMP_GT_OQ);
        const __mmask8 bad_exponent = static_cast<__mmask8>(_mm512_cmpeq_epi64_mask(exponent, zero_bits) |
                                                            _mm512_cmpeq_epi64_mask(exponent, exponent_mask));
        const __mmask8 scalar_lanes = static_cast<__mmask8>(~positive | bad_exponent);
        const __mmask8 power_of_two = _mm512_cmpeq_epi64_mask(fraction, zero_bits);
        // e as float64: the biased exponent placed in the mantissa of 2^52, minus 2^52, minus 1023 (exact)
        const __m512d e = _mm512_sub_pd(_mm512_sub_pd(_mm512_castsi512_pd(_mm512_or_si512(exponent, magic_bits)),
                                                      magic), bias);
        // near 1
        const __m512d distance = _mm512_sub_pd(v, one);
        const __mmask8 near = static_cast<__mmask8>(_mm512_cmp_pd_mask(distance, near_lo, _CMP_GT_OQ) &
                                                    _mm512_cmp_pd_mask(distance, near_hi, _CMP_LT_OQ));
        __m512d h_near, low_near;
        {
            const __m512d y = distance;
            __m512d p1, p1e, q, qe, p2, p2e, s, se;
            exact_product_v8(y, inv_hi, p1, p1e);
            exact_product_v8(y, y, q, qe);
            exact_product_v8(q, half_hi, p2, p2e);
            const __m512d tail = _mm512_add_pd(
                _mm512_add_pd(_mm512_mul_pd(y, inv_lo),
                              _mm512_add_pd(_mm512_mul_pd(qe, half_hi), _mm512_mul_pd(q, half_lo))),
                cubic_tail_v8(y, tab));
            two_sum_v8(p1, p2, s, se);
            h_near = s;
            low_near = _mm512_add_pd(se, _mm512_add_pd(p1e, _mm512_add_pd(p2e, tail)));
        }
        __m512d h_far, low_far;
        {
            const __m512d m = _mm512_castsi512_pd(_mm512_or_si512(fraction, one_bits));
            const __m512i cell = _mm512_srli_epi64(fraction, 45);
            const __m512i cell2 = _mm512_slli_epi64(cell, 1);
            const __m512d r = _mm512_i64gather_pd(cell, tab.r, 8);
            const __m512d t_hi = _mm512_i64gather_pd(cell2, &tab.t[0].hi, 8);
            const __m512d t_lo = _mm512_i64gather_pd(cell2, &tab.t[0].lo, 8);
            __m512d ph, pl, yh, yl, p1, p1e, q, qe, p2, p2e, s0, s0e, s1, s1e, s2, s2e;
            exact_product_v8(m, r, ph, pl);
            two_sum_v8(_mm512_sub_pd(ph, one), pl, yh, yl);
            exact_product_v8(yh, inv_hi, p1, p1e);
            exact_product_v8(yh, yh, q, qe);
            exact_product_v8(q, half_hi, p2, p2e);
            const __m512d first = _mm512_add_pd(_mm512_mul_pd(yh, inv_lo), _mm512_mul_pd(yl, inv_hi));
            const __m512d second = _mm512_add_pd(
                _mm512_mul_pd(_mm512_add_pd(qe, _mm512_mul_pd(_mm512_mul_pd(two, yh), yl)), half_hi),
                _mm512_mul_pd(q, half_lo));
            const __m512d tail = _mm512_add_pd(_mm512_add_pd(first, second), cubic_tail_v8(yh, tab));
            two_sum_v8(e, t_hi, s0, s0e);
            two_sum_v8(s0, p1, s1, s1e);
            two_sum_v8(s1, p2, s2, s2e);
            h_far = s2;
            low_far = _mm512_add_pd(s2e, _mm512_add_pd(s1e, _mm512_add_pd(s0e, _mm512_add_pd(t_lo,
                          _mm512_add_pd(p1e, _mm512_add_pd(p2e, tail))))));
        }
        const __m512d h = _mm512_mask_blend_pd(near, h_far, h_near);
        const __m512d low = _mm512_mask_blend_pd(near, low_far, low_near);
        const __m512d error = _mm512_mul_pd(ziv, _mm512_abs_pd(h));
        const __m512d below = _mm512_add_pd(h, _mm512_sub_pd(low, error));
        const __m512d above = _mm512_add_pd(h, _mm512_add_pd(low, error));
        const __mmask8 decided = _mm512_cmp_pd_mask(below, above, _CMP_EQ_OQ);
        // lanes for the scalar function: special inputs, and undecided lanes that are not powers of two
        const unsigned redo = static_cast<__mmask8>((scalar_lanes | ~(decided | power_of_two)) & valid);
        alignas(64) double input[8];
        if (redo) _mm512_store_pd(input, v);   // the inputs, in case out aliases x
        const __m512d result = _mm512_mask_blend_pd(power_of_two, below, e);
        if (lanes == 8) _mm512_storeu_pd(out + i, result);
        else _mm512_mask_storeu_pd(out + i, valid, result);
        if (redo) {
            for (int lane = 0; lane < 8; ++lane)
                if (redo & (1u << lane)) out[i + lane] = log2_correctly_rounded_impl<true>(input[lane]);
        }
    }
}

inline bool log2_batch_avx2_available() {
    static const bool available = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }();
    return available;
}

inline bool log2_batch_avx512_available() {
    static const bool available = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma");
    }();
    return available;
}

// The AVX-512 form is the default on AMD CPUs that have AVX-512. On the AVX-512 Xeon measured (Cascade Lake, one
// 512-bit FMA unit, lower clocks with 512-bit code) the CPU-Kernel was slower with it than with the AVX2 form.
inline bool log2_batch_avx512_preferred() {
    static const bool preferred = [] {
        __builtin_cpu_init();
        return log2_batch_avx512_available() && __builtin_cpu_is("amd");
    }();
    return preferred;
}
#endif

// The batch forms: "scalar" (the scalar function value by value), "avx2" and "avx512". The batch selects one by the
// features of the CPU alone (log2_batch_selected); the three give the same value for every input.
enum class Log2Batch { kScalar = 0, kAvx2 = 1, kAvx512 = 2 };

inline bool log2_batch_supported(Log2Batch form) {
    if (form == Log2Batch::kScalar) return true;
#if defined(__GNUC__) && defined(__x86_64__) && !defined(_WIN32) && !defined(TNX_DISABLE_X86_SIMD)
    if (form == Log2Batch::kAvx2) return log2_batch_avx2_available();
    if (form == Log2Batch::kAvx512) return log2_batch_avx512_available();
#endif
    return false;
}

inline Log2Batch log2_batch_selected() {
#if defined(__GNUC__) && defined(__x86_64__) && !defined(_WIN32) && !defined(TNX_DISABLE_X86_SIMD)
    if (log2_batch_avx512_preferred()) return Log2Batch::kAvx512;
#endif
    if (log2_batch_supported(Log2Batch::kAvx2)) return Log2Batch::kAvx2;
    return Log2Batch::kScalar;
}

// The batch in a given form (supported by the CPU, see log2_batch_supported).
inline void log2_correctly_rounded_batch_form(Log2Batch form, const double* x, double* out, int64_t count) {
#if defined(__GNUC__) && defined(__x86_64__) && !defined(_WIN32) && !defined(TNX_DISABLE_X86_SIMD)
    if (form == Log2Batch::kAvx512) return log2_correctly_rounded_avx512(x, out, count);
    if (form == Log2Batch::kAvx2) return log2_correctly_rounded_avx2(x, out, count);
#endif
    const Log2Function f = log2_correctly_rounded_function();
    for (int64_t i = 0; i < count; ++i) out[i] = f(x[i]);
}

inline void log2_correctly_rounded_batch(const double* x, double* out, int64_t count) {
    static const Log2Batch form = log2_batch_selected();
    log2_correctly_rounded_batch_form(form, x, out, count);
}

}  // namespace tnx_log2
