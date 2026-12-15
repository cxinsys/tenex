// Exact decimal expansion of a binary64 value and correct decimal rounding of it, for the
// spelling of the numeric label formatting. Textbook method: a binary64 m * 2^e is the
// integer m * 2^e for e >= 0 and m * 5^-e / 10^-e for e < 0.
//
// Integer arithmetic only; no snprintf, no locale, no floating-point environment.
#pragma once
#include <cstdint>
#include <cstring>

#include "../../portable_int128.h"

namespace tnx_traj::labels::detail {

// m * 2^e for a positive binary64 has at most 767 significant decimal digits
// (m < 2^53 and e >= -1074).
constexpr int kMaxExpansionDigits = 784;

// value = d[0] . d[1] d[2] ... d[count-1] * 10^point10, with d[0] != 0 and
// d[count-1] != 0 (no trailing zeros). Digits are stored as the numbers 0..9.
struct DecimalExpansion {
    uint8_t d[kMaxExpansionDigits];
    int count;
    int point10;
};

namespace expansion_internal {

constexpr uint32_t kLimbBase = 1000000000u;   // 10^9 per limb
constexpr int kLimbDigits = 9;
constexpr int kMaxLimbs = (kMaxExpansionDigits + kLimbDigits - 1) / kLimbDigits + 1;

struct LimbInteger {
    uint32_t limb[kMaxLimbs];   // little endian, base 10^9
    int size;
};

// x *= factor (factor < 2^31). Returns false if the capacity would be exceeded.
inline bool multiply_small(LimbInteger* x, uint32_t factor) {
    uint64_t carry = 0;
    for (int i = 0; i < x->size; ++i) {
        const uint64_t t = static_cast<uint64_t>(x->limb[i]) * factor + carry;
        x->limb[i] = static_cast<uint32_t>(t % kLimbBase);
        carry = t / kLimbBase;
    }
    while (carry != 0) {
        if (x->size == kMaxLimbs) return false;
        x->limb[x->size++] = static_cast<uint32_t>(carry % kLimbBase);
        carry /= kLimbBase;
    }
    return true;
}

}  // namespace expansion_internal

// Exact expansion of a positive finite nonzero binary64. Returns false only if an internal
// capacity check fails (it cannot for binary64 inputs).
inline bool expand_binary64(double r, DecimalExpansion* out) {
    using namespace expansion_internal;
    uint64_t bits = 0;
    std::memcpy(&bits, &r, sizeof bits);
    uint64_t m = bits & ((uint64_t{1} << 52) - 1);
    const int biased = static_cast<int>((bits >> 52) & 0x7ff);
    int e = 0;
    if (biased == 0x7ff) return false;
    if (biased != 0) {
        m |= uint64_t{1} << 52;
        e = biased - 1075;
    } else {
        e = -1074;
    }
    if (m == 0) return false;
    const int tz = tnx_wide::count_trailing_zeros64(m);
    m >>= tz;
    e += tz;

    LimbInteger x{};
    x.size = 0;
    while (m != 0) {
        x.limb[x.size++] = static_cast<uint32_t>(m % kLimbBase);
        m /= kLimbBase;
    }
    // multiply by 2^e (e > 0) or by 5^-e (e < 0)
    if (e > 0) {
        for (int left = e; left > 0;) {
            const int step = left < 30 ? left : 30;
            if (!multiply_small(&x, uint32_t{1} << step)) return false;
            left -= step;
        }
    } else if (e < 0) {
        for (int left = -e; left > 0;) {
            const int step = left < 13 ? left : 13;   // 5^13 < 2^31
            uint32_t f = 1;
            for (int i = 0; i < step; ++i) f *= 5u;
            if (!multiply_small(&x, f)) return false;
            left -= step;
        }
    }
    // digits, most significant first
    int count = 0;
    {
        uint32_t top = x.limb[x.size - 1];
        uint8_t tmp[kLimbDigits];
        int t = 0;
        while (top != 0) {
            tmp[t++] = static_cast<uint8_t>(top % 10u);
            top /= 10u;
        }
        while (t > 0) out->d[count++] = tmp[--t];
    }
    for (int i = x.size - 2; i >= 0; --i) {
        if (count + kLimbDigits > kMaxExpansionDigits) return false;
        uint32_t v = x.limb[i];
        for (int k = kLimbDigits - 1; k >= 0; --k) {
            out->d[count + k] = static_cast<uint8_t>(v % 10u);
            v /= 10u;
        }
        count += kLimbDigits;
    }
    // the integer has `count` digits; the value is that integer * 10^min(e, 0) when e < 0,
    // (for e >= 0 the integer already includes the factor 2^e)
    const int scale10 = e < 0 ? e : 0;
    out->point10 = count - 1 + scale10;
    while (count > 1 && out->d[count - 1] == 0) --count;
    out->count = count;
    return true;
}

// The value of an expansion rounded to a whole number of units 10^unit10 (nearest, ties to
// even), as digits without trailing zeros: value = d[0] . d[1] ... * 10^point10, or zero.
constexpr int kMaxRoundedDigits = 64;
struct RoundedDecimal {
    uint8_t d[kMaxRoundedDigits];
    int count;      // 0 when the rounded value is zero
    int point10;
};

// Round `in` to multiples of 10^unit10. Returns false when more than kMaxRoundedDigits
// digits would have to be kept (not reachable from the label formatting).
inline bool round_to_unit(const DecimalExpansion& in, int unit10, RoundedDecimal* out) {
    // digit i of `in` has weight 10^(point10 - i); keep the digits with weight >= 10^unit10
    const int keep = in.point10 - unit10 + 1;
    if (keep > kMaxRoundedDigits) return false;
    if (keep < 0) {           // value < 10^(unit10 - 1): rounds to zero
        out->count = 0;
        out->point10 = unit10;
        return true;
    }
    if (keep >= in.count) {   // exact: nothing is dropped
        std::memcpy(out->d, in.d, static_cast<size_t>(in.count));
        out->count = in.count;
        out->point10 = in.point10;
        return true;
    }
    // first dropped digit and whether anything nonzero follows it
    const uint8_t first_dropped = in.d[keep];
    const bool more = keep + 1 < in.count;   // trailing zeros were trimmed
    const bool last_odd = keep > 0 && (in.d[keep - 1] & 1u) != 0;   // keep == 0: kept value 0 (even)
    const bool up = first_dropped > 5 || (first_dropped == 5 && (more || last_odd));
    int count = keep;
    std::memcpy(out->d, in.d, static_cast<size_t>(keep));
    int point10 = in.point10;
    if (up) {
        int i = keep - 1;
        while (i >= 0 && out->d[i] == 9) {
            out->d[i] = 0;
            --i;
        }
        if (i >= 0) {
            out->d[i] = static_cast<uint8_t>(out->d[i] + 1);
        } else {
            // carry out of the leading digit: the value becomes 10^(point10 + 1)
            // (also covers keep == 0, rounding up to one unit 10^unit10)
            out->d[0] = 1;
            count = 1;
            point10 = in.point10 + 1;
        }
    }
    while (count > 0 && out->d[count - 1] == 0) --count;
    out->count = count;
    out->point10 = count == 0 ? unit10 : point10;
    return true;
}

}  // namespace tnx_traj::labels::detail
