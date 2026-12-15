// 128-bit integers and bit scans of the host and device code on every compiler.
//
// GCC and Clang (and nvcc with them as host compiler) have unsigned __int128 and __int128, and the code uses those
// types (TENEX_HAS_INT128 = 1). MSVC (and nvcc with cl as host compiler, also in device code) has no 128-bit integer
// type, and clang-cl (Clang with _MSC_VER) has the type but links against the MSVC runtime, which has no division for
// it: with any compiler that defines _MSC_VER the code uses the classes U128 and I128 below (TENEX_HAS_INT128 = 0),
// so that clang-cl and cl build the same code. They hold the value as two 64-bit
// words and give the results of the built-in types for every operation they define: addition, subtraction and
// multiplication modulo 2^128, division and remainder (truncated toward zero for I128), shifts, bitwise operations
// and comparisons (unsigned for U128, two's complement for I128), and conversions to the integer types (the low
// bits, as a cast of the built-in type). TENEX_FORCE_NO_INT128 (a define of a test build) selects the classes where
// the built-in types exist, so that their results can be compared with those of the built-in types.
//
// The bit scans count_leading_zeros64 and count_trailing_zeros64 (of a nonzero word) use the device intrinsics in
// device code, the MSVC intrinsics on MSVC and the GCC builtins otherwise; they give the same values everywhere.
#pragma once

#include <cstdint>
#include <type_traits>

#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
#include <intrin.h>
#endif

#if defined(__CUDACC__)
#define TNX_WIDE_HD __host__ __device__ inline
#define TNX_WIDE_HD_CONSTEXPR __host__ __device__ constexpr
#else
#define TNX_WIDE_HD inline
#define TNX_WIDE_HD_CONSTEXPR constexpr
#endif

#ifndef TENEX_HAS_INT128
#if defined(__SIZEOF_INT128__) && !defined(_MSC_VER) && !defined(TENEX_FORCE_NO_INT128)
#define TENEX_HAS_INT128 1
#else
#define TENEX_HAS_INT128 0
#endif
#endif

namespace tnx_wide {

// The number of leading zero bits of x != 0.
TNX_WIDE_HD int count_leading_zeros64(uint64_t x) {
#if defined(__CUDA_ARCH__)
    return __clzll(static_cast<long long>(x));
#elif defined(_MSC_VER)
    unsigned long index = 0;
    _BitScanReverse64(&index, x);
    return 63 - static_cast<int>(index);
#else
    return __builtin_clzll(x);
#endif
}

// The number of trailing zero bits of x != 0.
TNX_WIDE_HD int count_trailing_zeros64(uint64_t x) {
#if defined(__CUDA_ARCH__)
    return __ffsll(static_cast<long long>(x)) - 1;
#elif defined(_MSC_VER)
    unsigned long index = 0;
    _BitScanForward64(&index, x);
    return static_cast<int>(index);
#else
    return __builtin_ctzll(x);
#endif
}

// The number of trailing zero bits of x != 0.
TNX_WIDE_HD int count_trailing_zeros32(uint32_t x) {
#if defined(__CUDA_ARCH__)
    return __ffs(static_cast<int>(x)) - 1;
#elif defined(_MSC_VER)
    unsigned long index = 0;
    _BitScanForward(&index, x);
    return static_cast<int>(index);
#else
    return __builtin_ctz(x);
#endif
}

// The number of set bits of x.
TNX_WIDE_HD int count_set_bits32(uint32_t x) {
#if defined(__CUDA_ARCH__)
    return __popc(x);
#elif defined(_MSC_VER)
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    x = (x + (x >> 4)) & 0x0f0f0f0fu;
    return static_cast<int>((x * 0x01010101u) >> 24);
#else
    return __builtin_popcount(x);
#endif
}

// The high 64 bits of the 128-bit product a b.
TNX_WIDE_HD uint64_t multiply_high64(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__)
    return __umul64hi(a, b);
#elif TENEX_HAS_INT128
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#elif defined(_MSC_VER) && defined(_M_X64)
    return __umulh(a, b);
#else
    const uint64_t a0 = a & 0xffffffffull, a1 = a >> 32, b0 = b & 0xffffffffull, b1 = b >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t middle = (p00 >> 32) + (p01 & 0xffffffffull) + (p10 & 0xffffffffull);
    return p11 + (p01 >> 32) + (p10 >> 32) + (middle >> 32);
#endif
}

template <class T>
using if_integer = typename std::enable_if<std::is_integral<T>::value && !std::is_same<T, bool>::value, int>::type;

// An unsigned 128-bit integer (modulo 2^128), with the operations of unsigned __int128.
struct U128 {
    uint64_t lo = 0, hi = 0;

    U128() = default;
    // An integer, converted as to unsigned __int128 (a negative value is sign-extended, as its value modulo 2^128).
    template <class T, if_integer<T> = 0>
    TNX_WIDE_HD_CONSTEXPR U128(T value)
        : lo(static_cast<uint64_t>(value)), hi(std::is_signed<T>::value && value < T(0) ? ~uint64_t{0} : 0) {}
    TNX_WIDE_HD_CONSTEXPR U128(uint64_t high, uint64_t low, bool) : lo(low), hi(high) {}

    // The low bits as an integer type, as the cast of unsigned __int128.
    template <class T, if_integer<T> = 0>
    TNX_WIDE_HD_CONSTEXPR explicit operator T() const { return static_cast<T>(lo); }
    TNX_WIDE_HD_CONSTEXPR explicit operator bool() const { return (lo | hi) != 0; }
};

TNX_WIDE_HD U128 operator+(U128 a, U128 b) {
    const uint64_t lo = a.lo + b.lo;
    return U128(a.hi + b.hi + (lo < a.lo ? 1u : 0u), lo, true);
}
TNX_WIDE_HD U128 operator-(U128 a, U128 b) {
    return U128(a.hi - b.hi - (a.lo < b.lo ? 1u : 0u), a.lo - b.lo, true);
}
TNX_WIDE_HD U128 operator-(U128 a) { return U128(0) - a; }
TNX_WIDE_HD U128 operator~(U128 a) { return U128(~a.hi, ~a.lo, true); }
TNX_WIDE_HD U128 operator*(U128 a, U128 b) {
    return U128(multiply_high64(a.lo, b.lo) + a.lo * b.hi + a.hi * b.lo, a.lo * b.lo, true);
}
TNX_WIDE_HD U128 operator&(U128 a, U128 b) { return U128(a.hi & b.hi, a.lo & b.lo, true); }
TNX_WIDE_HD U128 operator|(U128 a, U128 b) { return U128(a.hi | b.hi, a.lo | b.lo, true); }
TNX_WIDE_HD U128 operator^(U128 a, U128 b) { return U128(a.hi ^ b.hi, a.lo ^ b.lo, true); }
// Shifts by 0 to 127 bits (a larger shift is undefined, as for the built-in type).
template <class S, if_integer<S> = 0>
TNX_WIDE_HD U128 operator<<(U128 a, S shift) {
    const int s = static_cast<int>(shift);
    if (s == 0) return a;
    if (s >= 64) return U128(a.lo << (s - 64), 0, true);
    return U128((a.hi << s) | (a.lo >> (64 - s)), a.lo << s, true);
}
template <class S, if_integer<S> = 0>
TNX_WIDE_HD U128 operator>>(U128 a, S shift) {
    const int s = static_cast<int>(shift);
    if (s == 0) return a;
    if (s >= 64) return U128(0, a.hi >> (s - 64), true);
    return U128(a.hi >> s, (a.lo >> s) | (a.hi << (64 - s)), true);
}
TNX_WIDE_HD bool operator==(U128 a, U128 b) { return a.lo == b.lo && a.hi == b.hi; }
TNX_WIDE_HD bool operator!=(U128 a, U128 b) { return !(a == b); }
TNX_WIDE_HD bool operator<(U128 a, U128 b) { return a.hi != b.hi ? a.hi < b.hi : a.lo < b.lo; }
TNX_WIDE_HD bool operator>(U128 a, U128 b) { return b < a; }
TNX_WIDE_HD bool operator<=(U128 a, U128 b) { return !(b < a); }
TNX_WIDE_HD bool operator>=(U128 a, U128 b) { return !(a < b); }

// Quotient and remainder of the 128-bit value (high, low) by d, for high < d (the quotient fits 64 bits): the
// division of a two-word number by a normalized one-word divisor in 32-bit digits (Hacker's Delight, divlu).
TNX_WIDE_HD uint64_t divide_two_words(uint64_t high, uint64_t low, uint64_t d, uint64_t* remainder) {
    const uint64_t base = uint64_t{1} << 32;
    const int s = count_leading_zeros64(d);
    d <<= s;
    const uint64_t d1 = d >> 32, d0 = d & 0xffffffffull;
    const uint64_t n32 = (high << s) | (s == 0 ? 0 : low >> (64 - s));
    const uint64_t n10 = low << s, n1 = n10 >> 32, n0 = n10 & 0xffffffffull;
    uint64_t q1 = n32 / d1, rest = n32 - q1 * d1;
    while (q1 >= base || q1 * d0 > base * rest + n1) {
        --q1;
        rest += d1;
        if (rest >= base) break;
    }
    const uint64_t n21 = n32 * base + n1 - q1 * d;
    uint64_t q0 = n21 / d1;
    rest = n21 - q0 * d1;
    while (q0 >= base || q0 * d0 > base * rest + n0) {
        --q0;
        rest += d1;
        if (rest >= base) break;
    }
    *remainder = (n21 * base + n0 - q0 * d) >> s;
    return q1 * base + q0;
}

// Quotient and remainder of n / d (d != 0).
TNX_WIDE_HD void divide(U128 n, U128 d, U128* quotient, U128* remainder) {
    if (n < d) {
        *quotient = U128(0);
        *remainder = n;
        return;
    }
    if (d.hi == 0) {
        // the high word, then the two words of its remainder and the low word
        const uint64_t q_high = n.hi / d.lo;
        uint64_t r = 0;
        const uint64_t q_low = divide_two_words(n.hi % d.lo, n.lo, d.lo, &r);
        *quotient = U128(q_high, q_low, true);
        *remainder = U128(r);
        return;
    }
    // A divisor of two words: a quotient below 2^64, one bit at a time from the highest set bit of n (n >= d > 0).
    U128 q(0), r(0);
    for (int bit = 127 - count_leading_zeros64(n.hi); bit >= 0; --bit) {
        r = (r << 1) | ((n >> bit) & U128(1));
        if (r >= d) {
            r = r - d;
            q = q | (U128(1) << bit);
        }
    }
    *quotient = q;
    *remainder = r;
}
TNX_WIDE_HD U128 operator/(U128 a, U128 b) {
    U128 q, r;
    divide(a, b, &q, &r);
    return q;
}
TNX_WIDE_HD U128 operator%(U128 a, U128 b) {
    U128 q, r;
    divide(a, b, &q, &r);
    return r;
}

TNX_WIDE_HD U128& operator+=(U128& a, U128 b) { return a = a + b; }
TNX_WIDE_HD U128& operator-=(U128& a, U128 b) { return a = a - b; }
TNX_WIDE_HD U128& operator*=(U128& a, U128 b) { return a = a * b; }
TNX_WIDE_HD U128& operator/=(U128& a, U128 b) { return a = a / b; }
TNX_WIDE_HD U128& operator%=(U128& a, U128 b) { return a = a % b; }
TNX_WIDE_HD U128& operator&=(U128& a, U128 b) { return a = a & b; }
TNX_WIDE_HD U128& operator|=(U128& a, U128 b) { return a = a | b; }
template <class S, if_integer<S> = 0>
TNX_WIDE_HD U128& operator<<=(U128& a, S shift) { return a = a << shift; }
template <class S, if_integer<S> = 0>
TNX_WIDE_HD U128& operator>>=(U128& a, S shift) { return a = a >> shift; }

// A signed 128-bit integer (two's complement, modulo 2^128), with the operations of __int128.
struct I128 {
    U128 bits;

    I128() = default;
    template <class T, if_integer<T> = 0>
    TNX_WIDE_HD_CONSTEXPR I128(T value) : bits(value) {}
    // The two's complement value of the bits, as the cast of unsigned __int128 to __int128.
    TNX_WIDE_HD_CONSTEXPR explicit I128(U128 value) : bits(value) {}

    TNX_WIDE_HD_CONSTEXPR explicit operator U128() const { return bits; }
    template <class T, if_integer<T> = 0>
    TNX_WIDE_HD_CONSTEXPR explicit operator T() const { return static_cast<T>(bits.lo); }
    TNX_WIDE_HD_CONSTEXPR explicit operator bool() const { return static_cast<bool>(bits); }
};

TNX_WIDE_HD bool negative(I128 a) { return (a.bits.hi >> 63) != 0; }
TNX_WIDE_HD I128 operator+(I128 a, I128 b) { return I128(a.bits + b.bits); }
TNX_WIDE_HD I128 operator-(I128 a, I128 b) { return I128(a.bits - b.bits); }
TNX_WIDE_HD I128 operator-(I128 a) { return I128(-a.bits); }
TNX_WIDE_HD I128 operator*(I128 a, I128 b) { return I128(a.bits * b.bits); }
// Truncated toward zero, as the built-in division (the remainder has the sign of the dividend).
TNX_WIDE_HD I128 operator/(I128 a, I128 b) {
    const U128 q = (negative(a) ? -a.bits : a.bits) / (negative(b) ? -b.bits : b.bits);
    return I128(negative(a) != negative(b) ? -q : q);
}
TNX_WIDE_HD I128 operator%(I128 a, I128 b) {
    const U128 r = (negative(a) ? -a.bits : a.bits) % (negative(b) ? -b.bits : b.bits);
    return I128(negative(a) ? -r : r);
}
TNX_WIDE_HD bool operator==(I128 a, I128 b) { return a.bits == b.bits; }
TNX_WIDE_HD bool operator!=(I128 a, I128 b) { return a.bits != b.bits; }
TNX_WIDE_HD bool operator<(I128 a, I128 b) {
    const int64_t ha = static_cast<int64_t>(a.bits.hi), hb = static_cast<int64_t>(b.bits.hi);
    return ha != hb ? ha < hb : a.bits.lo < b.bits.lo;
}
TNX_WIDE_HD bool operator>(I128 a, I128 b) { return b < a; }
TNX_WIDE_HD bool operator<=(I128 a, I128 b) { return !(b < a); }
TNX_WIDE_HD bool operator>=(I128 a, I128 b) { return !(a < b); }
TNX_WIDE_HD I128& operator+=(I128& a, I128 b) { return a = a + b; }
TNX_WIDE_HD I128& operator-=(I128& a, I128 b) { return a = a - b; }
TNX_WIDE_HD I128& operator*=(I128& a, I128 b) { return a = a * b; }

}  // namespace tnx_wide

// The 128-bit types of the code: the built-in types where the compiler has them, the classes above otherwise.
#if TENEX_HAS_INT128
using tnx_uint128 = unsigned __int128;
using tnx_int128 = __int128;
#else
using tnx_uint128 = tnx_wide::U128;
using tnx_int128 = tnx_wide::I128;
#endif
