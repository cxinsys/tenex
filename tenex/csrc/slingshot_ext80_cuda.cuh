/*
 * Finite IEEE-754 binary80 arithmetic for the Slingshot CUDA reference path.
 *
 * This implementation is adapted from Berkeley SoftFloat Release 3e.  The
 * representation and operation sequencing are specialized for device-side
 * round-to-nearest-even arithmetic with a 64-bit significand.
 *
 * Copyright 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018 The Regents of the
 * University of California.  All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the University nor the names of its contributors may
 *    be used to endorse or promote products derived from this software without
 *    specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#pragma once

#include <cstdint>

namespace tnx_pt::slingshot_ext80 {

struct Value {
    uint16_t sign_exp;
    uint64_t significand;
};

struct UInt128 {
    uint64_t high;
    uint64_t low;
};

struct UInt64Extra {
    uint64_t value;
    uint64_t extra;
};

constexpr uint64_t kIntegerBit = UINT64_C(0x8000000000000000);
constexpr int32_t kExponentBias = 0x3fff;

__device__ __forceinline__ Value pack(
        bool sign, int32_t exponent, uint64_t significand) {
    return Value{
        static_cast<uint16_t>((sign ? 0x8000U : 0U) |
                              static_cast<uint16_t>(exponent)),
        significand};
}

__device__ __forceinline__ bool sign(Value value) {
    return (value.sign_exp >> 15) != 0;
}

__device__ __forceinline__ int32_t exponent(Value value) {
    return value.sign_exp & 0x7fff;
}

__device__ __forceinline__ UInt64Extra shift_right_jam_extra(
        uint64_t value, uint64_t extra, uint32_t distance) {
    if (distance == 0) return UInt64Extra{value, extra};
    UInt64Extra result{};
    if (distance < 64) {
        result.value = value >> distance;
        result.extra = value << ((-distance) & 63);
    } else {
        result.value = 0;
        result.extra = distance == 64 ? value : static_cast<uint64_t>(value != 0);
    }
    result.extra |= static_cast<uint64_t>(extra != 0);
    return result;
}

__device__ __forceinline__ UInt128 shift_right_jam_128(
        uint64_t high, uint64_t low, uint32_t distance) {
    if (distance == 0) return UInt128{high, low};
    if (distance < 64) {
        const uint32_t opposite = (-distance) & 63;
        return UInt128{
            high >> distance,
            (high << opposite) | (low >> distance) |
                static_cast<uint64_t>((low << opposite) != 0)};
    }
    if (distance < 127) {
        const uint32_t local = distance & 63;
        const uint64_t discarded_mask =
            local == 0 ? 0 : (UINT64_C(1) << local) - 1;
        return UInt128{
            0,
            (high >> local) |
                static_cast<uint64_t>(((high & discarded_mask) | low) != 0)};
    }
    return UInt128{0, static_cast<uint64_t>((high | low) != 0)};
}

__device__ __forceinline__ UInt128 shift_left_128(
        uint64_t high, uint64_t low, uint32_t distance) {
    if (distance == 0) return UInt128{high, low};
    return UInt128{
        (high << distance) | (low >> ((-distance) & 63)),
        low << distance};
}

__device__ __forceinline__ UInt128 subtract_128(
        uint64_t a_high, uint64_t a_low,
        uint64_t b_high, uint64_t b_low) {
    const uint64_t low = a_low - b_low;
    return UInt128{a_high - b_high - static_cast<uint64_t>(a_low < b_low), low};
}

__device__ __forceinline__ uint64_t shift_right_jam(
        uint64_t value, uint32_t distance) {
    if (distance == 0) return value;
    if (distance < 64) {
        const uint64_t mask = (UINT64_C(1) << distance) - 1;
        return (value >> distance) |
            static_cast<uint64_t>((value & mask) != 0);
    }
    return static_cast<uint64_t>(value != 0);
}

__device__ __forceinline__ Value round_pack(
        bool result_sign, int32_t result_exp,
        uint64_t significand, uint64_t extra) {
    if (result_exp <= 0) {
        const UInt64Extra shifted = shift_right_jam_extra(
            significand, extra, static_cast<uint32_t>(1 - result_exp));
        result_exp = 0;
        significand = shifted.value;
        extra = shifted.extra;
    }
    if (result_exp >= 0x7fff)
        return pack(result_sign, 0x7fff, kIntegerBit);

    const bool increment = extra >= kIntegerBit;
    if (increment) {
        ++significand;
        if (significand == 0) {
            ++result_exp;
            significand = kIntegerBit;
        } else if (extra == kIntegerBit) {
            significand &= ~UINT64_C(1);
        }
    }
    if (result_exp == 0 && (significand & kIntegerBit)) result_exp = 1;
    if (result_exp >= 0x7fff)
        return pack(result_sign, 0x7fff, kIntegerBit);
    return pack(result_sign, result_exp, significand);
}

__device__ __forceinline__ Value normalize_round_pack(
        bool result_sign, int32_t result_exp,
        uint64_t significand, uint64_t extra) {
    if (significand == 0) {
        if (extra == 0) return pack(false, 0, 0);
        result_exp -= 64;
        significand = extra;
        extra = 0;
    }
    const int shift = __clzll(significand);
    result_exp -= shift;
    if (shift != 0) {
        const UInt128 shifted = shift_left_128(
            significand, extra, static_cast<uint32_t>(shift));
        significand = shifted.high;
        extra = shifted.low;
    }
    return round_pack(result_sign, result_exp, significand, extra);
}

__device__ __forceinline__ Value from_double(double input) {
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(input));
    const bool input_sign = (bits >> 63) != 0;
    int32_t input_exp = static_cast<int32_t>((bits >> 52) & 0x7ff);
    uint64_t fraction = bits & UINT64_C(0x000fffffffffffff);
    if (input_exp == 0x7ff) {
        return pack(
            input_sign, 0x7fff,
            fraction ? UINT64_C(0xc000000000000000) : kIntegerBit);
    }
    if (input_exp == 0) {
        if (fraction == 0) return pack(input_sign, 0, 0);
        const int shift = __clzll(fraction) - 11;
        input_exp = 1 - shift;
        fraction <<= shift;
    }
    return pack(
        input_sign, input_exp + 0x3c00,
        (fraction | UINT64_C(0x0010000000000000)) << 11);
}

__device__ __forceinline__ double to_double(Value input) {
    const bool input_sign = sign(input);
    const int32_t input_exp = exponent(input);
    const uint64_t input_sig = input.significand;
    if ((input_exp | input_sig) == 0)
        return __longlong_as_double(
            static_cast<long long>(static_cast<uint64_t>(input_sign) << 63));
    if (input_exp == 0x7fff) {
        const uint64_t result =
            (static_cast<uint64_t>(input_sign) << 63) |
            UINT64_C(0x7ff0000000000000) |
            ((input_sig & UINT64_C(0x7fffffffffffffff))
                 ? UINT64_C(0x0008000000000000) : 0);
        return __longlong_as_double(static_cast<long long>(result));
    }

    uint64_t significand = (input_sig >> 1) | (input_sig & 1);
    int32_t result_exp = input_exp - 0x3c01;
    constexpr uint64_t increment = 0x200;
    uint64_t round_bits = significand & 0x3ff;
    if (result_exp < 0) {
        significand = shift_right_jam(
            significand, static_cast<uint32_t>(-result_exp));
        result_exp = 0;
        round_bits = significand & 0x3ff;
    } else if (result_exp > 0x7fd ||
               (result_exp == 0x7fd &&
                significand + increment >= kIntegerBit)) {
        const uint64_t result =
            (static_cast<uint64_t>(input_sign) << 63) |
            UINT64_C(0x7ff0000000000000);
        return __longlong_as_double(static_cast<long long>(result));
    }
    significand = (significand + increment) >> 10;
    if (round_bits == 0x200) significand &= ~UINT64_C(1);
    if (significand == 0) result_exp = 0;
    const uint64_t result =
        (static_cast<uint64_t>(input_sign) << 63) +
        (static_cast<uint64_t>(result_exp) << 52) + significand;
    return __longlong_as_double(static_cast<long long>(result));
}

__device__ __forceinline__ Value add_magnitudes(
        Value left, Value right, bool result_sign) {
    int32_t left_exp = exponent(left);
    int32_t right_exp = exponent(right);
    uint64_t left_sig = left.significand;
    uint64_t right_sig = right.significand;
    int32_t exp_difference = left_exp - right_exp;
    uint64_t result_extra = 0;
    int32_t result_exp = 0;

    if (exp_difference == 0) {
        if (left_exp == 0x7fff) return left;
        uint64_t result_sig = left_sig + right_sig;
        if (result_sig == 0 && left_exp == 0) return pack(result_sign, 0, 0);
        if (left_exp == 0)
            return normalize_round_pack(result_sign, 1, result_sig, 0);
        result_exp = left_exp;
        const UInt64Extra shifted = shift_right_jam_extra(result_sig, 0, 1);
        result_sig = shifted.value | kIntegerBit;
        return round_pack(
            result_sign, result_exp + 1, result_sig, shifted.extra);
    }

    if (exp_difference < 0) {
        if (right_exp == 0x7fff) return pack(result_sign, 0x7fff, right_sig);
        result_exp = right_exp;
        if (left_exp == 0) {
            ++exp_difference;
            if (exp_difference == 0) goto aligned;
        }
        {
            const UInt64Extra shifted = shift_right_jam_extra(
                left_sig, 0, static_cast<uint32_t>(-exp_difference));
            left_sig = shifted.value;
            result_extra = shifted.extra;
        }
    } else {
        if (left_exp == 0x7fff) return left;
        result_exp = left_exp;
        if (right_exp == 0) {
            --exp_difference;
            if (exp_difference == 0) goto aligned;
        }
        {
            const UInt64Extra shifted = shift_right_jam_extra(
                right_sig, 0, static_cast<uint32_t>(exp_difference));
            right_sig = shifted.value;
            result_extra = shifted.extra;
        }
    }
aligned:
    {
        uint64_t result_sig = left_sig + right_sig;
        if (result_sig & kIntegerBit)
            return round_pack(
                result_sign, result_exp, result_sig, result_extra);
        const UInt64Extra shifted = shift_right_jam_extra(
            result_sig, result_extra, 1);
        result_sig = shifted.value | kIntegerBit;
        return round_pack(
            result_sign, result_exp + 1, result_sig, shifted.extra);
    }
}

__device__ __forceinline__ Value subtract_magnitudes(
        Value left, Value right, bool result_sign) {
    int32_t left_exp = exponent(left);
    int32_t right_exp = exponent(right);
    uint64_t left_sig = left.significand;
    uint64_t right_sig = right.significand;
    int32_t exp_difference = left_exp - right_exp;
    int32_t result_exp = 0;
    UInt128 difference{};

    if (exp_difference == 0) {
        if (left_sig == right_sig) return pack(false, 0, 0);
        result_exp = left_exp == 0 ? 1 : left_exp;
        if (left_sig < right_sig) {
            result_sign = !result_sign;
            difference = subtract_128(right_sig, 0, left_sig, 0);
        } else {
            difference = subtract_128(left_sig, 0, right_sig, 0);
        }
        return normalize_round_pack(
            result_sign, result_exp, difference.high, difference.low);
    }

    if (exp_difference < 0) {
        result_exp = right_exp;
        if (left_exp == 0) ++exp_difference;
        const UInt128 aligned = shift_right_jam_128(
            left_sig, 0, static_cast<uint32_t>(-exp_difference));
        result_sign = !result_sign;
        difference = subtract_128(
            right_sig, 0, aligned.high, aligned.low);
    } else {
        result_exp = left_exp;
        if (right_exp == 0) --exp_difference;
        const UInt128 aligned = shift_right_jam_128(
            right_sig, 0, static_cast<uint32_t>(exp_difference));
        difference = subtract_128(
            left_sig, 0, aligned.high, aligned.low);
    }
    return normalize_round_pack(
        result_sign, result_exp, difference.high, difference.low);
}

__device__ __forceinline__ Value add(Value left, Value right) {
    if (sign(left) == sign(right))
        return add_magnitudes(left, right, sign(left));
    return subtract_magnitudes(left, right, sign(left));
}

__device__ __forceinline__ Value subtract(Value left, Value right) {
    right.sign_exp ^= 0x8000U;
    return add(left, right);
}

__device__ __forceinline__ Value multiply(Value left, Value right) {
    const bool result_sign = sign(left) ^ sign(right);
    const int32_t left_exp = exponent(left);
    const int32_t right_exp = exponent(right);
    if (left_exp == 0x7fff || right_exp == 0x7fff)
        return pack(result_sign, 0x7fff, kIntegerBit);
    if (left.significand == 0 || right.significand == 0)
        return pack(result_sign, 0, 0);
    uint64_t low = left.significand * right.significand;
    uint64_t high = __umul64hi(left.significand, right.significand);
    int32_t result_exp = left_exp + right_exp - kExponentBias;
    if (high & kIntegerBit) {
        ++result_exp;
    } else {
        high = (high << 1) | (low >> 63);
        low <<= 1;
    }
    return round_pack(result_sign, result_exp, high, low);
}

__device__ __forceinline__ Value divide(Value numerator, Value denominator) {
    const bool result_sign = sign(numerator) ^ sign(denominator);
    const int32_t numerator_exp = exponent(numerator);
    const int32_t denominator_exp = exponent(denominator);
    if (numerator_exp == 0x7fff || denominator.significand == 0)
        return pack(result_sign, 0x7fff, kIntegerBit);
    if (denominator_exp == 0x7fff || numerator.significand == 0)
        return pack(result_sign, 0, 0);

    int32_t result_exp = numerator_exp - denominator_exp + kExponentBias;
    uint64_t remainder;
    if (numerator.significand >= denominator.significand) {
        remainder = numerator.significand - denominator.significand;
    } else {
        --result_exp;
        remainder = (numerator.significand << 1) - denominator.significand;
    }
    uint64_t quotient = kIntegerBit;
    for (int bit = 62; bit >= 0; --bit) {
        const bool carry = (remainder >> 63) != 0;
        remainder <<= 1;
        if (carry || remainder >= denominator.significand) {
            remainder -= denominator.significand;
            quotient |= UINT64_C(1) << bit;
        }
    }
    const bool carry = (remainder >> 63) != 0;
    const uint64_t doubled_remainder = remainder << 1;
    const bool greater_than_half =
        carry || doubled_remainder > denominator.significand;
    const bool exactly_half =
        !carry && doubled_remainder == denominator.significand;
    if (greater_than_half || (exactly_half && (quotient & 1))) {
        ++quotient;
        if (quotient == 0) {
            ++result_exp;
            quotient = kIntegerBit;
        }
    }
    return pack(result_sign, result_exp, quotient);
}

__device__ __forceinline__ Value add_double(Value accumulator, double value) {
    return add(accumulator, from_double(value));
}

__device__ __forceinline__ Value zero() {
    return pack(false, 0, 0);
}

}  // namespace tnx_pt::slingshot_ext80
