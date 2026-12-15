/*
 * x87 binary80 arithmetic for the extended-precision reductions of curve_reductions.h
 * (host and CUDA device, header-only).
 *
 * The finite arithmetic is adapted from Berkeley SoftFloat Release 3e (upstream
 * distribution SoftFloat-3e.zip from http://www.jhauser.us/arithmetic/SoftFloat.html,
 * SHA-256 21130ce885d35c1fe73fc1e1bf2244178167e05c6747cad5f450cc991714c746), restricted
 * to round-to-nearest-even and 80-bit rounding precision, made host/device inline:
 *   source/s_shiftRightJam64.c, s_shiftRightJam64Extra.c, s_shortShiftRightJam64Extra.c,
 *   s_shiftRightJam128.c, s_sub128.c, s_shortShiftLeft128.c, s_normSubnormalExtF80Sig.c,
 *   s_normSubnormalF64Sig.c, s_roundPackToExtF80.c, s_normRoundPackToExtF80.c,
 *   s_addMagsExtF80.c, s_subMagsExtF80.c, extF80_add.c, f64_to_extF80.c,
 *   extF80_to_f64.c, s_roundPackToF64.c; extF80_div.c for the special cases and the
 *   operand normalization.
 * Not derived from SoftFloat: the fast path of the addition (add_fast, equal to the
 * general SoftFloat-derived path for its operands), the x87 NaN operand rules and the NaN
 * payload and signaling-status handling of the conversions, the quotient of the
 * division (a textbook 128-by-64-bit long division instead of SoftFloat's reciprocal
 * approximation), the overflow rule of the sums and the x86 SSE NaN results of the
 * binary64 divide/multiply helpers.
 *
 * License for Berkeley SoftFloat Release 3e
 *
 * John R. Hauser
 * 2018 January 20
 *
 * The following applies to the whole of SoftFloat Release 3e as well as to
 * each source file individually.
 *
 * Copyright 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018 The Regents of the
 * University of California.  All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 *  1. Redistributions of source code must retain the above copyright notice,
 *     this list of conditions, and the following disclaimer.
 *
 *  2. Redistributions in binary form must reproduce the above copyright
 *     notice, this list of conditions, and the following disclaimer in the
 *     documentation and/or other materials provided with the distribution.
 *
 *  3. Neither the name of the University nor the names of its contributors
 *     may be used to endorse or promote products derived from this software
 *     without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE REGENTS AND CONTRIBUTORS "AS IS", AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE, ARE
 * DISCLAIMED.  IN NO EVENT SHALL THE REGENTS OR CONTRIBUTORS BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
 * THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
#pragma once

#include <cstdint>
#include <cstring>

#include "../../portable_int128.h"
#include "../common/traj_common.h"

namespace tnx_traj::curve {

// Opaque binary80 value: sign (bit 15) and biased exponent (bits 0..14) of sign_exp,
// and the 64-bit significand with its explicit integer bit (bit 63).
struct Ext80 {
    uint16_t sign_exp;
    uint64_t significand;
};

namespace detail {

constexpr uint64_t k_integer_bit = UINT64_C(0x8000000000000000);
constexpr uint64_t k_quiet_bit = UINT64_C(0x4000000000000000);
constexpr uint64_t k_fraction_mask = UINT64_C(0x7fffffffffffffff);
constexpr int32_t k_max_exponent = 0x7fff;
constexpr int32_t k_bias = 0x3fff;
// binary64 bit patterns: NA (low 32 bits 1954), the default NaN, the x86 default NaN and
// the two infinities.
constexpr uint64_t k_missing_nan_bits = UINT64_C(0x7ff00000000007a2);
constexpr uint64_t k_default_nan_bits = UINT64_C(0x7ff8000000000000);
constexpr uint64_t k_indefinite_bits = UINT64_C(0xfff8000000000000);
constexpr uint64_t k_pos_inf_bits = UINT64_C(0x7ff0000000000000);
constexpr uint64_t k_neg_inf_bits = UINT64_C(0xfff0000000000000);

// ------------------------------------------------------------------ bit access
TNX_TRAJ_HD uint64_t bits_of(double value) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint64_t>(__double_as_longlong(value));
#else
    uint64_t bits;
    std::memcpy(&bits, &value, sizeof bits);
    return bits;
#endif
}

TNX_TRAJ_HD double double_of(uint64_t bits) {
#if defined(__CUDA_ARCH__)
    return __longlong_as_double(static_cast<long long>(bits));
#else
    double value;
    std::memcpy(&value, &bits, sizeof value);
    return value;
#endif
}

// Leading zero bits of a non-zero 64-bit value.
TNX_TRAJ_HD int leading_zeros(uint64_t value) {
#if defined(__CUDA_ARCH__)
    return __clzll(static_cast<long long>(value));
#elif defined(_MSC_VER)
    return tnx_wide::count_leading_zeros64(value);
#else
    return __builtin_clzll(value);
#endif
}

TNX_TRAJ_HD bool is_nan_bits(uint64_t bits) {
    return (bits & UINT64_C(0x7fffffffffffffff)) > k_pos_inf_bits;
}
TNX_TRAJ_HD bool is_finite_bits(uint64_t bits) {
    return (bits & k_pos_inf_bits) != k_pos_inf_bits;
}
// NA: any NaN whose low 32 bits are 1954.
TNX_TRAJ_HD bool is_missing_nan_bits(uint64_t bits) {
    return is_nan_bits(bits) && (bits & UINT64_C(0xffffffff)) == 1954U;
}

TNX_TRAJ_HD Ext80 make(bool negative, int32_t exponent, uint64_t significand) {
    Ext80 value;
    value.sign_exp = static_cast<uint16_t>((negative ? 0x8000U : 0U) |
                                           (static_cast<uint32_t>(exponent) & 0x7fffU));
    value.significand = significand;
    return value;
}
TNX_TRAJ_HD bool sign_of(Ext80 value) { return (value.sign_exp >> 15) != 0; }
TNX_TRAJ_HD int32_t exponent_of(Ext80 value) { return value.sign_exp & 0x7fff; }
TNX_TRAJ_HD bool is_nan(Ext80 value) {
    return exponent_of(value) == k_max_exponent && (value.significand & k_fraction_mask) != 0;
}
TNX_TRAJ_HD bool is_inf(Ext80 value) {
    return exponent_of(value) == k_max_exponent && (value.significand & k_fraction_mask) == 0;
}
TNX_TRAJ_HD bool is_signaling(Ext80 value) {
    return is_nan(value) && (value.significand & k_quiet_bit) == 0;
}
TNX_TRAJ_HD Ext80 quieted(Ext80 value) {
    value.significand |= k_quiet_bit;
    return value;
}
// x87 "real indefinite", the default NaN of an invalid operation.
TNX_TRAJ_HD Ext80 indefinite() { return make(true, k_max_exponent, k_integer_bit | k_quiet_bit); }

// ------------------------------------------------------------------ SoftFloat primitives
struct Sig64Extra {
    uint64_t v;
    uint64_t extra;
};
struct Sig128 {
    uint64_t high;
    uint64_t low;
};

// s_shiftRightJam64.c (dist must not be zero).
TNX_TRAJ_HD uint64_t jam_right_64(uint64_t a, uint32_t dist) {
    return dist < 63 ? (a >> dist) | static_cast<uint64_t>((a << ((0U - dist) & 63U)) != 0)
                     : static_cast<uint64_t>(a != 0);
}

// s_shiftRightJam64Extra.c (dist must not be zero).
TNX_TRAJ_HD Sig64Extra jam_right_64_extra(uint64_t a, uint64_t extra, uint32_t dist) {
    Sig64Extra z;
    if (dist < 64) {
        z.v = a >> dist;
        z.extra = a << ((0U - dist) & 63U);
    } else {
        z.v = 0;
        z.extra = dist == 64 ? a : static_cast<uint64_t>(a != 0);
    }
    z.extra |= static_cast<uint64_t>(extra != 0);
    return z;
}

// s_shortShiftRightJam64Extra.c (dist in 1..63).
TNX_TRAJ_HD Sig64Extra short_jam_right_64_extra(uint64_t a, uint64_t extra, uint32_t dist) {
    Sig64Extra z;
    z.v = a >> dist;
    z.extra = (a << ((0U - dist) & 63U)) | static_cast<uint64_t>(extra != 0);
    return z;
}

// s_shiftRightJam128.c (dist must not be zero).
TNX_TRAJ_HD Sig128 jam_right_128(uint64_t a64, uint64_t a0, uint32_t dist) {
    Sig128 z;
    if (dist < 64) {
        const uint32_t negative_dist = (0U - dist) & 63U;
        z.high = a64 >> dist;
        z.low = (a64 << negative_dist) | (a0 >> dist) |
                static_cast<uint64_t>((a0 << negative_dist) != 0);
    } else {
        z.high = 0;
        z.low = dist < 127
                    ? (a64 >> (dist & 63U)) |
                          static_cast<uint64_t>(
                              ((a64 & ((UINT64_C(1) << (dist & 63U)) - 1)) | a0) != 0)
                    : static_cast<uint64_t>((a64 | a0) != 0);
    }
    return z;
}

// s_sub128.c
TNX_TRAJ_HD Sig128 sub_128(uint64_t a64, uint64_t a0, uint64_t b64, uint64_t b0) {
    Sig128 z;
    z.low = a0 - b0;
    z.high = a64 - b64 - static_cast<uint64_t>(a0 < b0);
    return z;
}

// s_shortShiftLeft128.c (dist in 1..63).
TNX_TRAJ_HD Sig128 short_left_128(uint64_t a64, uint64_t a0, uint32_t dist) {
    Sig128 z;
    z.high = (a64 << dist) | (a0 >> ((0U - dist) & 63U));
    z.low = a0 << dist;
    return z;
}

// s_roundPackToExtF80.c, 80-bit precision, round to nearest even. `sig` carries the
// integer bit at bit 63 (or is subnormal); `extra` holds the bits below it.
TNX_TRAJ_HD Ext80 round_pack(bool sign, int32_t exp, uint64_t sig, uint64_t extra) {
    bool increment = k_integer_bit <= extra;
    if (0x7ffd <= static_cast<uint32_t>(exp - 1)) {
        if (exp <= 0) {
            const Sig64Extra shifted = jam_right_64_extra(sig, extra, static_cast<uint32_t>(1 - exp));
            exp = 0;
            sig = shifted.v;
            extra = shifted.extra;
            increment = k_integer_bit <= extra;
            if (increment) {
                ++sig;
                if ((extra & k_fraction_mask) == 0) sig &= ~UINT64_C(1);
                exp = (sig & k_integer_bit) != 0;
            }
            return make(sign, exp, sig);
        }
        if (0x7ffe < exp || (exp == 0x7ffe && sig == ~UINT64_C(0) && increment))
            return make(sign, k_max_exponent, k_integer_bit);  // overflow to infinity
    }
    if (increment) {
        ++sig;
        if (sig == 0) {
            ++exp;
            sig = k_integer_bit;
        } else if ((extra & k_fraction_mask) == 0) {
            sig &= ~UINT64_C(1);
        }
    }
    return make(sign, exp, sig);
}

// s_normRoundPackToExtF80.c
TNX_TRAJ_HD Ext80 norm_round_pack(bool sign, int32_t exp, uint64_t sig, uint64_t extra) {
    if (sig == 0) {
        if (extra == 0) return make(sign, 0, 0);
        exp -= 64;
        sig = extra;
        extra = 0;
    }
    const int shift = leading_zeros(sig);
    exp -= shift;
    if (shift != 0) {
        const Sig128 shifted = short_left_128(sig, extra, static_cast<uint32_t>(shift));
        sig = shifted.high;
        extra = shifted.low;
    }
    return round_pack(sign, exp, sig, extra);
}

// s_addMagsExtF80.c (NaN operands are handled by the caller).
TNX_TRAJ_HD Ext80 add_magnitudes(Ext80 a, Ext80 b, bool sign) {
    const int32_t exp_a = exponent_of(a);
    const int32_t exp_b = exponent_of(b);
    uint64_t sig_a = a.significand;
    uint64_t sig_b = b.significand;
    int32_t exp_diff = exp_a - exp_b;
    int32_t exp_z;
    uint64_t sig_z;
    uint64_t sig_z_extra = 0;
    if (exp_diff == 0) {
        if (exp_a == k_max_exponent) return a;  // two infinities of this sign
        sig_z = sig_a + sig_b;
        if (exp_a == 0) {
            if (sig_z == 0) return make(sign, 0, 0);
            const int shift = leading_zeros(sig_z);
            return round_pack(sign, 1 - shift, sig_z << shift, 0);
        }
        exp_z = exp_a;
    } else {
        if (exp_diff < 0) {
            if (exp_b == k_max_exponent) return make(sign, k_max_exponent, b.significand);
            exp_z = exp_b;
            bool aligned = false;
            if (exp_a == 0) {
                ++exp_diff;
                aligned = exp_diff == 0;
            }
            if (!aligned) {
                const Sig64Extra shifted = jam_right_64_extra(sig_a, 0, static_cast<uint32_t>(-exp_diff));
                sig_a = shifted.v;
                sig_z_extra = shifted.extra;
            }
        } else {
            if (exp_a == k_max_exponent) return a;
            exp_z = exp_a;
            bool aligned = false;
            if (exp_b == 0) {
                --exp_diff;
                aligned = exp_diff == 0;
            }
            if (!aligned) {
                const Sig64Extra shifted = jam_right_64_extra(sig_b, 0, static_cast<uint32_t>(exp_diff));
                sig_b = shifted.v;
                sig_z_extra = shifted.extra;
            }
        }
        sig_z = sig_a + sig_b;
        if (sig_z & k_integer_bit) return round_pack(sign, exp_z, sig_z, sig_z_extra);
    }
    // Carry out of bit 63: shift right by one and restore the integer bit.
    const Sig64Extra shifted = short_jam_right_64_extra(sig_z, sig_z_extra, 1);
    return round_pack(sign, exp_z + 1, shifted.v | k_integer_bit, shifted.extra);
}

// s_subMagsExtF80.c (NaN operands are handled by the caller).
TNX_TRAJ_HD Ext80 subtract_magnitudes(Ext80 a, Ext80 b, bool sign) {
    const int32_t exp_a = exponent_of(a);
    const int32_t exp_b = exponent_of(b);
    uint64_t sig_a = a.significand;
    uint64_t sig_b = b.significand;
    int32_t exp_diff = exp_a - exp_b;
    int32_t exp_z;
    uint64_t sig_extra = 0;
    Sig128 sig128;
    if (exp_diff == 0) {
        if (exp_a == k_max_exponent) return indefinite();  // infinity minus infinity
        exp_z = exp_a == 0 ? 1 : exp_a;
        if (sig_b < sig_a) {
            sig128 = sub_128(sig_a, 0, sig_b, 0);
        } else if (sig_a < sig_b) {
            sign = !sign;
            sig128 = sub_128(sig_b, 0, sig_a, 0);
        } else {
            return make(false, 0, 0);  // exact cancellation: +0 when rounding to nearest
        }
    } else if (exp_diff < 0) {
        if (exp_b == k_max_exponent) return make(!sign, k_max_exponent, k_integer_bit);
        bool aligned = false;
        if (exp_a == 0) {
            ++exp_diff;
            aligned = exp_diff == 0;
        }
        if (!aligned) {
            const Sig128 shifted = jam_right_128(sig_a, 0, static_cast<uint32_t>(-exp_diff));
            sig_a = shifted.high;
            sig_extra = shifted.low;
        }
        exp_z = exp_b;
        sign = !sign;
        sig128 = sub_128(sig_b, 0, sig_a, sig_extra);
    } else {
        if (exp_a == k_max_exponent) return a;
        bool aligned = false;
        if (exp_b == 0) {
            --exp_diff;
            aligned = exp_diff == 0;
        }
        if (!aligned) {
            const Sig128 shifted = jam_right_128(sig_b, 0, static_cast<uint32_t>(exp_diff));
            sig_b = shifted.high;
            sig_extra = shifted.low;
        }
        exp_z = exp_a;
        sig128 = sub_128(sig_a, 0, sig_b, sig_extra);
    }
    return norm_round_pack(sign, exp_z, sig128.high, sig128.low);
}

// ------------------------------------------------------------------ conversions
// binary64 -> binary80 (f64_to_extF80.c, exact). A NaN keeps sign and payload in the top
// 52 fraction bits and keeps its signaling status unless `quiet`.
TNX_TRAJ_HD Ext80 from_double(double input, bool quiet) {
    const uint64_t bits = bits_of(input);
    const bool sign = (bits >> 63) != 0;
    int32_t exp = static_cast<int32_t>((bits >> 52) & 0x7ff);
    uint64_t frac = bits & UINT64_C(0x000fffffffffffff);
    if (exp == 0x7ff) {
        if (frac == 0) return make(sign, k_max_exponent, k_integer_bit);
        uint64_t significand = k_integer_bit | (frac << 11);
        if (quiet) significand |= k_quiet_bit;
        return make(sign, k_max_exponent, significand);
    }
    if (exp == 0) {
        if (frac == 0) return make(sign, 0, 0);
        const int shift = leading_zeros(frac) - 11;  // s_normSubnormalF64Sig.c
        exp = 1 - shift;
        frac <<= shift;
    }
    return make(sign, exp + 0x3c00, (frac | UINT64_C(0x0010000000000000)) << 11);
}

// Exact conversion of a count 1 <= n < 2^63.
TNX_TRAJ_HD Ext80 from_count(int64_t count) {
    if (count <= 0) return make(false, 0, 0);
    const uint64_t value = static_cast<uint64_t>(count);
    const int shift = leading_zeros(value);
    return make(false, k_bias + 63 - shift, value << shift);
}

// binary80 -> binary64 (extF80_to_f64.c with s_roundPackToF64.c): one rounding to
// nearest even with gradual underflow. A NaN keeps its sign and its top 52 fraction bits
// (quiet bit included).
TNX_TRAJ_HD double to_double(Ext80 input) {
    const bool sign = sign_of(input);
    int32_t exp = exponent_of(input);
    uint64_t sig = input.significand;
    const uint64_t sign_bits = static_cast<uint64_t>(sign) << 63;
    if ((static_cast<uint64_t>(exp) | sig) == 0) return double_of(sign_bits);
    if (exp == k_max_exponent) {
        if ((sig & k_fraction_mask) == 0) return double_of(sign_bits | k_pos_inf_bits);
        uint64_t fraction = (sig >> 11) & UINT64_C(0x000fffffffffffff);
        // Unreachable for values built from binary64 operands; keep the result a NaN.
        if (fraction == 0) fraction = UINT64_C(0x0008000000000000);
        return double_of(sign_bits | k_pos_inf_bits | fraction);
    }
    sig = (sig >> 1) | (sig & 1);  // short shift right by one with jamming
    exp -= 0x3c01;
    uint64_t round_bits = sig & 0x3ff;
    if (exp < 0 || exp >= 0x7fd) {
        if (exp < 0) {
            sig = jam_right_64(sig, static_cast<uint32_t>(-exp));
            exp = 0;
            round_bits = sig & 0x3ff;
        } else if (0x7fd < exp || k_integer_bit <= sig + 0x200) {
            return double_of(sign_bits | k_pos_inf_bits);
        }
    }
    sig = (sig + 0x200) >> 10;
    if (round_bits == 0x200) sig &= ~UINT64_C(1);
    if (sig == 0) exp = 0;
    return double_of(sign_bits + (static_cast<uint64_t>(exp) << 52) + sig);
}

// ------------------------------------------------------------------ NaN rules
// NaN result of a two-operand x87 operation (Intel SDM Vol. 1, Table 4-7): a quiet NaN
// beats a signaling one; two NaNs of the same kind give the one with the larger
// significand, and on equal significands the one with positive sign; the result is quiet.
TNX_TRAJ_HD Ext80 propagate_nan(Ext80 a, Ext80 b) {
    const bool a_nan = is_nan(a);
    const bool b_nan = is_nan(b);
    if (a_nan && b_nan) {
        const bool a_sig = is_signaling(a);
        const bool b_sig = is_signaling(b);
        if (a_sig != b_sig) return quieted(a_sig ? b : a);
        if (a.significand > b.significand) return quieted(a);
        if (b.significand > a.significand) return quieted(b);
        return quieted(sign_of(a) ? b : a);
    }
    return quieted(a_nan ? a : b);
}

// ------------------------------------------------------------------ operations
// General x87 FADD semantics (extF80_add.c dispatch), round to nearest even, 64-bit
// precision: every operand class (zeros, subnormals, infinities, NaNs, overflow).
TNX_TRAJ_HD Ext80 add_general(Ext80 a, Ext80 b) {
    if (is_nan(a) || is_nan(b)) return propagate_nan(a, b);
    if (sign_of(a) == sign_of(b)) return add_magnitudes(a, b, sign_of(a));
    return subtract_magnitudes(a, b, sign_of(a));
}

// General x87 FSUB semantics: a - b.
TNX_TRAJ_HD Ext80 subtract_general(Ext80 a, Ext80 b) {
    if (is_nan(a) || is_nan(b)) return propagate_nan(a, b);
    if (sign_of(a) == sign_of(b)) return subtract_magnitudes(a, b, sign_of(a));
    return add_magnitudes(a, b, sign_of(a));
}

// ---- Fast path of the addition (not from SoftFloat; exactly the results of add_general) ----
// Eligible operands: normal values (integer bit set) with biased exponent in
// [k_fast_min_exponent, k_fast_max_exponent] whose exponents differ by at most 63, and
// true zeros next to such a value. In that range
//   - a carry plus a rounding carry raise the exponent by at most 2, so no result
//     overflows (0x7ffc + 2 = 0x7ffe), and
//   - cancellation lowers it by at most 64, so no result is subnormal (65 - 64 = 1);
// every binary64 value converts to an exponent in [0x3bcd, 0x43fe]. Everything else
// (subnormal, infinite and NaN operands, exponents near the ends of the range,
// exponent differences above 63, two zeros) takes add_general.
//
// The core is written for a single GPU thread, where every instruction of the
// dependency chain costs several cycles: the operand swap and the carry and rounding
// steps are selects, the only data-dependent branches are the sign case and the
// fallbacks, and the general routine is kept out of line on the device.
constexpr int32_t k_fast_min_exponent = 65;
constexpr int32_t k_fast_max_exponent = 0x7ffc;

TNX_TRAJ_HD bool fast_normal(Ext80 v) {
    return static_cast<uint32_t>(exponent_of(v) - k_fast_min_exponent) <=
               static_cast<uint32_t>(k_fast_max_exponent - k_fast_min_exponent) &&
           (v.significand & k_integer_bit) != 0;
}
TNX_TRAJ_HD bool true_zero(Ext80 v) { return (v.sign_exp & 0x7fff) == 0 && v.significand == 0; }

// a + b for two eligible normal operands given unpacked (biased exponent, significand,
// sign bit). Returns false, leaving *out alone, when the exponents differ by more than
// 63 (the caller then takes add_general).
TNX_TRAJ_HD bool fast_core(int32_t ea, uint64_t sa, uint32_t na, int32_t eb, uint64_t sb,
                         uint32_t nb, Ext80* out) {
    // Order by magnitude so that |x| >= |y|.
    const bool swap = (eb > ea) | ((eb == ea) & (sb > sa));
    const int32_t ex = swap ? eb : ea;
    const int32_t ey = swap ? ea : eb;
    const uint64_t sx = swap ? sb : sa;
    const uint64_t sy = swap ? sa : sb;
    const uint32_t nx = swap ? nb : na;
    const uint32_t d = static_cast<uint32_t>(ex - ey);
    if (d > 63) return false;
    // y aligned to x: integer part hi, the shifted-out bits exactly in lo.
    const uint64_t hi = sy >> d;
    const uint64_t lo = d != 0 ? (sy << ((64U - d) & 63U)) : 0;
    const bool lo_nonzero = lo != 0;
    uint64_t sig, extra;
    int32_t exp;
    if (na == nb) {
        const uint64_t sum = sx + hi;
        const bool carry = sum < sx;  // carry out of bit 63: shift right, keep the sticky bit
        sig = carry ? ((sum >> 1) | k_integer_bit) : sum;
        extra = carry ? ((sum << 63) | static_cast<uint64_t>(lo_nonzero)) : lo;
        exp = ex + static_cast<int32_t>(carry);
    } else {
        // 128-bit difference (sx, 0) - (hi, lo) >= 0.
        uint64_t dhi = sx - hi - static_cast<uint64_t>(lo_nonzero);
        uint64_t dlo = 0 - lo;
        if (dhi & k_integer_bit) {
            // Still normalized (the common case when |x| is well above |y|): no shift,
            // the same bits as the general normalization with a shift of 0.
            sig = dhi;
            extra = dlo;
            exp = ex;
            sig += static_cast<uint64_t>((extra | (sig & 1)) > k_integer_bit);
            const bool wrapped = sig == 0;
            *out = make(nx != 0, exp + static_cast<int32_t>(wrapped), wrapped ? k_integer_bit : sig);
            return true;
        }
        const bool high_zero = dhi == 0;
        if (high_zero && dlo == 0) {  // exact cancellation (d == 0, equal significands): +0
            *out = make(false, 0, 0);
            return true;
        }
        // high_zero only for d == 1: the value is exactly dlo * 2^-64 (no rounding).
        dhi = high_zero ? dlo : dhi;
        dlo = high_zero ? 0 : dlo;
        const int shift = leading_zeros(dhi);
        sig = (dhi << shift) | ((dlo >> 1) >> (63 - shift));
        extra = dlo << shift;
        exp = ex - (high_zero ? 64 : 0) - shift;
    }
    // Round to nearest even at 64 bits: up when extra > 1/2, or extra == 1/2 and sig odd.
    sig += static_cast<uint64_t>((extra | (sig & 1)) > k_integer_bit);
    const bool wrapped = sig == 0;  // all ones rounded up
    exp += static_cast<int32_t>(wrapped);
    sig = wrapped ? k_integer_bit : sig;
    *out = make(nx != 0, exp, sig);
    return true;
}

// Writes a + b to *out and returns true when the fast path applies; returns false
// (and leaves *out alone) otherwise.
TNX_TRAJ_HD bool add_fast(Ext80 a, Ext80 b, Ext80* out) {
    const bool a_normal = fast_normal(a);
    const bool b_normal = fast_normal(b);
    if (a_normal && b_normal)
        return fast_core(exponent_of(a), a.significand, static_cast<uint32_t>(a.sign_exp >> 15),
                         exponent_of(b), b.significand, static_cast<uint32_t>(b.sign_exp >> 15), out);
    if (a_normal && true_zero(b)) {
        *out = a;  // a + (+-0) = a
        return true;
    }
    if (b_normal && true_zero(a)) {
        *out = b;
        return true;
    }
    return false;
}

// Out-of-line fallbacks on the device keep the hot loop of the reductions short.
#if defined(__CUDACC__)
#define TNX_TRAJ_CURVE_COLD [[maybe_unused]] static __host__ __device__ __noinline__
#else
#define TNX_TRAJ_CURVE_COLD [[maybe_unused]] static inline
#endif

TNX_TRAJ_CURVE_COLD Ext80 add_general_cold(Ext80 a, Ext80 b) { return add_general(a, b); }

TNX_TRAJ_CURVE_COLD Ext80 add_double_general_cold(Ext80 acc, double term, bool quiet) {
    const Ext80 b = from_double(term, quiet);
    Ext80 result;
    if (add_fast(acc, b, &result)) return result;  // e.g. +0 accumulator plus a number
    return add_general(acc, b);
}

// x87 FADD semantics, round to nearest even, 64-bit precision.
TNX_TRAJ_HD Ext80 add(Ext80 a, Ext80 b) {
    Ext80 result;
    if (add_fast(a, b, &result)) return result;
    return add_general_cold(a, b);
}

// acc + binary64 term (discipline M when !quiet, L when quiet). The fast path decodes a
// normal binary64 term in place; zero terms leave a normal accumulator unchanged.
TNX_TRAJ_HD Ext80 add_double(Ext80 acc, double term, bool quiet) {
    const uint64_t bits = bits_of(term);
    const uint32_t field = static_cast<uint32_t>(bits >> 52) & 0x7ffU;
    if (fast_normal(acc)) {
        if (field - 1U < 0x7feU) {
            Ext80 result;
            if (fast_core(exponent_of(acc), acc.significand, static_cast<uint32_t>(acc.sign_exp >> 15),
                          static_cast<int32_t>(field) + 0x3c00, (bits << 11) | k_integer_bit,
                          static_cast<uint32_t>(bits >> 63), &result))
                return result;
        } else if ((bits << 1) == 0) {
            return acc;
        }
    }
    return add_double_general_cold(acc, term, quiet);
}

// x87 FSUB semantics: a - b (= a + (-b) once NaN operands are settled, which keeps the
// sign of a NaN operand).
TNX_TRAJ_HD Ext80 subtract(Ext80 a, Ext80 b) {
    if (is_nan(a) || is_nan(b)) return propagate_nan(a, b);
    b.sign_exp ^= 0x8000U;
    return add(a, b);
}

// x87 FDIV semantics: a / b. Special cases and operand normalization as extF80_div.c;
// the 64-bit quotient comes from one exact 128-by-64-bit division, its remainder gives
// the round bit and the sticky bit.
TNX_TRAJ_HD Ext80 divide(Ext80 a, Ext80 b) {
    if (is_nan(a) || is_nan(b)) return propagate_nan(a, b);
    const bool sign = sign_of(a) != sign_of(b);
    int32_t exp_a = exponent_of(a);
    int32_t exp_b = exponent_of(b);
    uint64_t sig_a = a.significand;
    uint64_t sig_b = b.significand;
    if (exp_a == k_max_exponent) {
        if (exp_b == k_max_exponent) return indefinite();
        return make(sign, k_max_exponent, k_integer_bit);
    }
    if (exp_b == k_max_exponent) return make(sign, 0, 0);
    if (exp_b == 0) exp_b = 1;
    if ((sig_b & k_integer_bit) == 0) {
        if (sig_b == 0) {
            if (sig_a == 0) return indefinite();
            return make(sign, k_max_exponent, k_integer_bit);
        }
        const int shift = leading_zeros(sig_b);
        exp_b -= shift;
        sig_b <<= shift;
    }
    if (exp_a == 0) exp_a = 1;
    if ((sig_a & k_integer_bit) == 0) {
        if (sig_a == 0) return make(sign, 0, 0);
        const int shift = leading_zeros(sig_a);
        exp_a -= shift;
        sig_a <<= shift;
    }
    int32_t exp_z = exp_a - exp_b + k_bias;
    using u128 = tnx_uint128;
    u128 numerator;
    if (sig_a < sig_b) {
        --exp_z;
        numerator = static_cast<u128>(sig_a) << 64;
    } else {
        numerator = static_cast<u128>(sig_a) << 63;
    }
    const u128 quotient = numerator / sig_b;  // in [2^63, 2^64)
    const u128 remainder = numerator - quotient * sig_b;
    const u128 twice = remainder << 1;
    const bool round_bit = twice >= sig_b;
    const u128 rest = round_bit ? twice - sig_b : twice;
    const uint64_t extra = (round_bit ? k_integer_bit : 0) | static_cast<uint64_t>(rest != 0);
    return round_pack(sign, exp_z, static_cast<uint64_t>(quotient), extra);
}

// ------------------------------------------------------------------ reduction helpers
// |value| > DBL_MAX for a finite binary80 value.
TNX_TRAJ_HD bool magnitude_above_dbl_max(Ext80 value) {
    const int32_t e = exponent_of(value);
    if (e == k_max_exponent) return false;
    return e > 0x43fe || (e == 0x43fe && value.significand > UINT64_C(0xfffffffffffff800));
}

// Overflow rule of the sums: a finite total beyond +-DBL_MAX becomes +-infinity.
TNX_TRAJ_HD double to_double_sum_rule(Ext80 total) {
    if (magnitude_above_dbl_max(total))
        return double_of(sign_of(total) ? k_neg_inf_bits : k_pos_inf_bits);
    return to_double(total);
}

// binary64 arithmetic with the NaN results of x86-64 SSE (first NaN operand quieted, else
// the second; an invalid operation gives the default NaN fff8000000000000), so that host
// and device agree bit for bit.
TNX_TRAJ_HD double x86_quiet(double value) {
    return double_of(bits_of(value) | UINT64_C(0x0008000000000000));
}

TNX_TRAJ_HD double x86_divide(double a, double b) {
    if (is_nan_bits(bits_of(a))) return x86_quiet(a);
    if (is_nan_bits(bits_of(b))) return x86_quiet(b);
#if defined(__CUDA_ARCH__)
    const double result = __ddiv_rn(a, b);
#else
    const double result = a / b;
#endif
    if (is_nan_bits(bits_of(result))) return double_of(k_indefinite_bits);
    return result;
}

TNX_TRAJ_HD double x86_multiply(double a, double b) {
    if (is_nan_bits(bits_of(a))) return x86_quiet(a);
    if (is_nan_bits(bits_of(b))) return x86_quiet(b);
#if defined(__CUDA_ARCH__)
    const double result = __dmul_rn(a, b);
#else
    const double result = a * b;
#endif
    if (is_nan_bits(bits_of(result))) return double_of(k_indefinite_bits);
    return result;
}

}  // namespace detail

// ---- Public binary80 accumulator interface ----

TNX_TRAJ_HD Ext80 ext80_zero() { return detail::make(false, 0, 0); }

// Discipline M: the term enters as a binary64 operand and keeps its signaling status.
TNX_TRAJ_HD Ext80 ext80_add_m(Ext80 acc, double term) { return detail::add_double(acc, term, false); }

// Discipline L: the term is converted to binary80 with quieting first.
TNX_TRAJ_HD Ext80 ext80_add_l(Ext80 acc, double term) { return detail::add_double(acc, term, true); }

TNX_TRAJ_HD double ext80_to_double(Ext80 acc) { return detail::to_double(acc); }

}  // namespace tnx_traj::curve
