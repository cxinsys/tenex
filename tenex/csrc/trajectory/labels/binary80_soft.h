// Software binary80 arithmetic for the numeric label formatting (the scaled value from
// which the decimal exponent and the digit count are read). Integer arithmetic with
// 128-bit unsigned integers (portable_int128.h); no long double, no floating-point environment.
//
// Only what the formatter needs: positive normal binary80 numbers far from overflow and
// underflow, exact conversion from binary64, multiplication and division with one rounding
// to nearest (ties to even) at 64-bit precision, exact comparison, and rounding to the
// nearest integer (ties to even). The exponent range is not limited (int32_t), so no
// result here overflows or underflows.
#pragma once
#include <cstdint>
#include <cstring>

#include "../../portable_int128.h"
#include "scale_powers.h"

namespace tnx_traj::labels::detail {

using u128 = tnx_uint128;

// Exact binary80 value of a positive finite nonzero binary64 (subnormals included).
inline Binary80Bits b80_from_binary64(double r) {
    uint64_t bits = 0;
    std::memcpy(&bits, &r, sizeof bits);
    const uint64_t fraction = bits & ((uint64_t{1} << 52) - 1);
    const int biased = static_cast<int>((bits >> 52) & 0x7ff);
    Binary80Bits v{};
    if (biased != 0) {
        // r = (2^52 + fraction) * 2^(biased - 1075)
        v.significand = (fraction | (uint64_t{1} << 52)) << 11;
        v.exponent = biased - 1023;
    } else {
        // r = fraction * 2^-1074, fraction != 0
        const int lead = tnx_wide::count_leading_zeros64(fraction);
        v.significand = fraction << lead;
        v.exponent = -1074 + 63 - lead;
    }
    return v;
}

// Exact binary80 value of a positive integer v (0 < v < 2^64, so no rounding).
constexpr Binary80Bits b80_from_uint64(uint64_t v) {
    if (v == 0) return Binary80Bits{0, 0};   // not a normal number; never used
    int lead = 0;
    while (((v << lead) >> 63) == 0) ++lead;
    return Binary80Bits{v << lead, 63 - lead};
}

// Round q * 2^0 + rem / 2^sh to an integer, ties to even, where rem < 2^sh (1 <= sh <= 64).
inline u128 b80_round_quotient(u128 q, u128 rem, int sh) {
    const u128 half = u128{1} << (sh - 1);
    if (rem > half || (rem == half && (q & 1) != 0)) q += 1;
    return q;
}

// Normalize a rounded significand that may have reached 2^64.
inline Binary80Bits b80_pack(u128 q, int32_t exponent) {
    if ((q >> 64) != 0) {   // rounding carried to 2^64 = 2^63 * 2
        q >>= 1;
        exponent += 1;
    }
    return Binary80Bits{static_cast<uint64_t>(q), exponent};
}

// a * b with one rounding (64-bit significand, nearest, ties to even).
inline Binary80Bits b80_mul(Binary80Bits a, Binary80Bits b) {
    // a * b = (sa * sb) * 2^(ea + eb - 126), sa * sb in [2^126, 2^128)
    const u128 p = static_cast<u128>(a.significand) * b.significand;
    int32_t e = a.exponent + b.exponent;
    int sh = 63;
    if ((p >> 127) != 0) {
        sh = 64;
        e += 1;
    }
    const u128 q = p >> sh;
    const u128 rem = p & ((u128{1} << sh) - 1);
    return b80_pack(b80_round_quotient(q, rem, sh), e);
}

// a / b with one rounding (64-bit significand, nearest, ties to even).
inline Binary80Bits b80_div(Binary80Bits a, Binary80Bits b) {
    // a / b = (sa / sb) * 2^(ea - eb), sa / sb in (1/2, 2)
    int32_t e = a.exponent - b.exponent;
    u128 num;
    if (a.significand >= b.significand) {
        num = static_cast<u128>(a.significand) << 63;   // quotient in [2^63, 2^64)
    } else {
        num = static_cast<u128>(a.significand) << 64;   // quotient in (2^63, 2^64)
        e -= 1;
    }
    u128 q = num / b.significand;
    const u128 rem = num % b.significand;
    const u128 twice = rem << 1;                         // < 2^65, no overflow in 128 bits
    if (twice > b.significand || (twice == b.significand && (q & 1) != 0)) q += 1;
    return b80_pack(q, e);
}

// Exact comparison of positive normal values: true when a < b.
inline bool b80_less(Binary80Bits a, Binary80Bits b) {
    if (a.exponent != b.exponent) return a.exponent < b.exponent;
    return a.significand < b.significand;
}

// Nearest integer, ties to even, of a positive value below 2^64. Returns false when the
// value is 2^64 or more.
inline bool b80_round_to_integer(Binary80Bits a, uint64_t* out) {
    if (a.exponent >= 64) return false;
    if (a.exponent >= 63) {   // exponent 63: the significand is the integer
        *out = a.significand;
        return true;
    }
    if (a.exponent < -1) {    // value < 1/2
        *out = 0;
        return true;
    }
    const int sh = 63 - a.exponent;                      // 1 .. 64
    const u128 s = a.significand;
    const u128 q = s >> sh;
    const u128 rem = s & ((u128{1} << sh) - 1);
    const u128 r = b80_round_quotient(q, rem, sh);
    if ((r >> 64) != 0) return false;
    *out = static_cast<uint64_t>(r);
    return true;
}

}  // namespace tnx_traj::labels::detail
