/* Exact software emulation of the x87 binary80 arithmetic used by the
 * OpenBLAS x86_64 DNRM2 kernel (kernel/x86_64/nrm2.S, see OPENBLAS-NOTICE.txt
 * in dense/), for use where long double is not x87 binary80 (CUDA device).
 *
 * Contract emulated (Linux x86-64 default x87 control word, 64-bit precision,
 * round to nearest even):
 *   - every input double is loaded exactly,
 *   - each square x*x is rounded once to a 64-bit significand,
 *   - each accumulation a+t is rounded once to a 64-bit significand,
 *   - fsqrt is rounded once to a 64-bit significand,
 *   - the result is stored as binary64 (second rounding, nearest even).
 * Only non-negative operands are supported (squares and sums of squares).
 * Exponents are kept in int32, so binary64 inputs can never underflow or
 * overflow inside the emulation; only the final binary64 store can overflow.
 *
 * All arithmetic is integer arithmetic, identical on host and device.
 */
#pragma once
#include <cstdint>
#include <cstring>
#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
#include <intrin.h>
#endif

#if defined(__CUDACC__)
#define F80_HD __host__ __device__ __forceinline__
#else
#define F80_HD inline
#endif

namespace tnx_dpt {

struct F80 {
    std::uint64_t m;  // significand, top bit set when nonzero
    std::int32_t e;   // value = m * 2^(e - 63), m == 0 means +0
};

F80_HD std::uint64_t f80_double_bits(double x) {
#if defined(__CUDA_ARCH__)
    return static_cast<std::uint64_t>(__double_as_longlong(x));
#else
    std::uint64_t b;
    std::memcpy(&b, &x, sizeof b);
    return b;
#endif
}

F80_HD double f80_bits_double(std::uint64_t b) {
#if defined(__CUDA_ARCH__)
    return __longlong_as_double(static_cast<long long>(b));
#else
    double x;
    std::memcpy(&x, &b, sizeof x);
    return x;
#endif
}

F80_HD int f80_clz64(std::uint64_t x) {  // x != 0
#if defined(__CUDA_ARCH__)
    return __clzll(static_cast<long long>(x));
#elif defined(_MSC_VER)
    unsigned long index;
    _BitScanReverse64(&index, x);
    return 63 - static_cast<int>(index);
#else
    return __builtin_clzll(x);
#endif
}

F80_HD std::uint64_t f80_mulhi(std::uint64_t a, std::uint64_t b) {
#if defined(__CUDA_ARCH__)
    return __umul64hi(a, b);
#elif defined(_MSC_VER)
    std::uint64_t high;
    _umul128(a, b, &high);
    return high;
#else
    return static_cast<std::uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}

// Exact magnitude of a finite binary64 value.
F80_HD F80 f80_from_abs_double(double x) {
    const std::uint64_t b = f80_double_bits(x) & 0x7fffffffffffffffULL;
    if (b == 0) return F80{0, 0};
    const int exponent = static_cast<int>(b >> 52);
    const std::uint64_t fraction = b & 0x000fffffffffffffULL;
    if (exponent == 0) {
        const int lz = f80_clz64(fraction);
        return F80{fraction << lz, -1074 - lz + 63};
    }
    return F80{(fraction | 0x0010000000000000ULL) << 11, exponent - 1023};
}

// Round-to-nearest-even of the 128-bit significand (hi, lo) to 64 bits.
F80_HD F80 f80_round128(std::uint64_t hi, std::uint64_t lo, bool sticky, std::int32_t e) {
    const bool guard = (lo >> 63) != 0;
    const bool rest = ((lo << 1) != 0) || sticky;
    if (guard && (rest || (hi & 1))) {
        ++hi;
        if (hi == 0) { hi = 0x8000000000000000ULL; ++e; }
    }
    return F80{hi, e};
}

// x87 FMUL of two exact values, rounded to a 64-bit significand.
F80_HD F80 f80_mul(F80 a, F80 b) {
    if (a.m == 0 || b.m == 0) return F80{0, 0};
    std::uint64_t hi = f80_mulhi(a.m, b.m);
    std::uint64_t lo = a.m * b.m;
    std::int32_t e = a.e + b.e;
    if (hi >> 63) {
        e += 1;
    } else {
        hi = (hi << 1) | (lo >> 63);
        lo <<= 1;
    }
    return f80_round128(hi, lo, false, e);
}

F80_HD F80 f80_square_double(double x) {
    const F80 a = f80_from_abs_double(x);
    return f80_mul(a, a);
}

// x87 FADD of two non-negative values, rounded to a 64-bit significand.
F80_HD F80 f80_add_nonnegative(F80 a, F80 b) {
    if (a.m == 0) return b;
    if (b.m == 0) return a;
    if (a.e < b.e || (a.e == b.e && a.m < b.m)) { const F80 t = a; a = b; b = t; }
    const std::int64_t d = static_cast<std::int64_t>(a.e) - b.e;
    std::uint64_t bhi, blo;
    bool sticky = false;
    if (d == 0) { bhi = b.m; blo = 0; }
    else if (d < 64) { bhi = b.m >> d; blo = b.m << (64 - d); }
    else if (d == 64) { bhi = 0; blo = b.m; }
    else if (d < 128) { bhi = 0; blo = b.m >> (d - 64); sticky = (b.m << (128 - d)) != 0; }
    else { bhi = 0; blo = 0; sticky = true; }
    std::uint64_t hi = a.m + bhi;
    std::uint64_t lo = blo;
    std::int32_t e = a.e;
    if (hi < a.m) {
        sticky = sticky || (lo & 1);
        lo = (lo >> 1) | (hi << 63);
        hi = (hi >> 1) | 0x8000000000000000ULL;
        e += 1;
    }
    return f80_round128(hi, lo, sticky, e);
}

// x87 FSQRT, rounded to a 64-bit significand (exact halfway cases cannot occur).
F80_HD F80 f80_sqrt(F80 a) {
    if (a.m == 0) return a;
    const std::int32_t E = a.e - 63;  // value = m * 2^E
    std::uint64_t xhi, xlo;
    std::int32_t ep;
    if ((E & 1) == 0) { xhi = a.m; xlo = 0; ep = E - 64; }
    else { xhi = a.m >> 1; xlo = a.m << 63; ep = E - 63; }
    // Restoring digit-by-digit square root of the 128-bit X = (xhi, xlo).
    std::uint64_t s = 0;
    std::uint64_t rhi = 0, rlo = 0;  // remainder, < 2^67 in a 128-bit pair
    for (int i = 63; i >= 0; --i) {
        // remainder = (remainder << 2) | next two bits of X
        const std::uint64_t two = i >= 32 ? (xhi >> (2 * (i - 32))) & 3ULL
                                          : (xlo >> (2 * i)) & 3ULL;
        rhi = (rhi << 2) | (rlo >> 62);
        rlo = (rlo << 2) | two;
        // trial = (s << 2) | 1 as a 128-bit pair
        const std::uint64_t thi = s >> 62;
        const std::uint64_t tlo = (s << 2) | 1ULL;
        const bool ge = rhi > thi || (rhi == thi && rlo >= tlo);
        if (ge) {
            const std::uint64_t borrow = rlo < tlo ? 1ULL : 0ULL;
            rlo -= tlo;
            rhi -= thi + borrow;
            s = (s << 1) | 1ULL;
        } else {
            s <<= 1;
        }
    }
    // Round to nearest: round up when remainder > s.
    std::int32_t e = ep / 2 + 63;
    const bool up = rhi != 0 || rlo > s;
    if (up) {
        ++s;
        if (s == 0) { s = 0x8000000000000000ULL; ++e; }
    }
    return F80{s, e};
}

// FST to binary64: round to nearest even, with gradual underflow.
F80_HD double f80_to_double(F80 a) {
    if (a.m == 0) return 0.0;
    std::int32_t E = a.e;
    if (E > 1023) return f80_bits_double(0x7ff0000000000000ULL);
    if (E >= -1022) {
        std::uint64_t mant = a.m >> 11;
        const std::uint64_t rem = a.m & 0x7ffULL;
        const bool guard = (rem >> 10) != 0;
        const bool sticky = (rem & 0x3ffULL) != 0;
        if (guard && (sticky || (mant & 1))) {
            ++mant;
            if (mant == (1ULL << 53)) {
                mant >>= 1;
                ++E;
                if (E > 1023) return f80_bits_double(0x7ff0000000000000ULL);
            }
        }
        return f80_bits_double((static_cast<std::uint64_t>(E + 1023) << 52) |
                               (mant & 0x000fffffffffffffULL));
    }
    // Subnormal binary64: value / 2^-1074 = m * 2^(E + 1011), shift right.
    const std::int64_t sh = -(static_cast<std::int64_t>(E) + 1011);  // > 11
    std::uint64_t mant, guard_bits;
    bool guard, sticky;
    if (sh >= 65) return 0.0;  // value < 2^-1076: rounds to zero
    if (sh == 64) {
        mant = 0;
        guard = (a.m >> 63) != 0;
        sticky = (a.m << 1) != 0;
    } else {
        mant = a.m >> sh;
        guard_bits = a.m << (64 - sh);
        guard = (guard_bits >> 63) != 0;
        sticky = (guard_bits << 1) != 0;
    }
    if (guard && (sticky || (mant & 1))) ++mant;
    return f80_bits_double(mant);
}

// The complete OpenBLAS nrm2.S lane order for unit stride, executed
// sequentially. Lane l accumulates x[8b+l] then x[8b+l+4]; the n%8 tail goes
// to lane 0; the result is fsqrt(l3 + ((l2 + l0) + l1)).
F80_HD double f80_nrm2_sequential(long long n, const double *x) {
    F80 lanes[4] = {F80{0, 0}, F80{0, 0}, F80{0, 0}, F80{0, 0}};
    if (n <= 0) return 0.0;
    long long i = 0;
    for (; i + 8 <= n; i += 8) {
        for (int lane = 0; lane < 4; ++lane) {
            lanes[lane] = f80_add_nonnegative(lanes[lane], f80_square_double(x[i + lane]));
            lanes[lane] = f80_add_nonnegative(lanes[lane], f80_square_double(x[i + lane + 4]));
        }
    }
    for (; i < n; ++i) lanes[0] = f80_add_nonnegative(lanes[0], f80_square_double(x[i]));
    const F80 a = f80_add_nonnegative(lanes[2], lanes[0]);
    const F80 b = f80_add_nonnegative(a, lanes[1]);
    const F80 c = f80_add_nonnegative(lanes[3], b);
    return f80_to_double(f80_sqrt(c));
}

// Combination of four lane accumulators exactly as in nrm2.S (.L998/.L999).
F80_HD double f80_nrm2_combine(const F80 *lanes) {
    const F80 a = f80_add_nonnegative(lanes[2], lanes[0]);
    const F80 b = f80_add_nonnegative(a, lanes[1]);
    const F80 c = f80_add_nonnegative(lanes[3], b);
    return f80_to_double(f80_sqrt(c));
}

// Element k of lane chain l in the unit-stride nrm2.S order.
F80_HD long long f80_nrm2_chain_index(long long n, int lane, long long k) {
    const long long blocks8 = n / 8;
    if (k < 2 * blocks8) return 8 * (k >> 1) + lane + 4 * (k & 1);
    return 8 * blocks8 + (k - 2 * blocks8);  // lane 0 tail only
}

F80_HD long long f80_nrm2_chain_length(long long n, int lane) {
    const long long blocks8 = n / 8;
    return 2 * blocks8 + (lane == 0 ? n - 8 * blocks8 : 0);
}

// Classification of one square t against an accumulator window A = M*2^(e-63)
// (M in [2^63, 2^64)): the exactly rounded increment q in units of 2^(e-63)
// when the step stays inside the binade and is not a halfway case; otherwise
// stop = true and the step must be executed with f80_add_nonnegative.
F80_HD void f80_window_increment(F80 t, std::int32_t e, std::uint64_t &q, bool &stop) {
    q = 0;
    stop = false;
    if (t.m == 0) return;
    const std::int64_t d = static_cast<std::int64_t>(e) - t.e;
    if (d < 0) { stop = true; return; }
    if (d == 0) { q = t.m; return; }
    if (d < 64) {
        q = t.m >> d;
        const std::uint64_t r = t.m & ((1ULL << d) - 1ULL);
        const std::uint64_t h = 1ULL << (d - 1);
        if (r > h) ++q;
        else if (r == h) stop = true;
        return;
    }
    if (d == 64) {
        if (t.m > 0x8000000000000000ULL) q = 1;
        else if (t.m == 0x8000000000000000ULL) stop = true;
        return;
    }
}

F80_HD std::uint64_t f80_saturating_add(std::uint64_t a, std::uint64_t b) {
    const std::uint64_t s = a + b;
    return s < a ? ~0ULL : s;
}

}  // namespace tnx_dpt
