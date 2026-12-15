// Numeric label formatting: the decimal text of one binary64 with at most 15 significant
// digits, fixed or scientific notation, decimal point ".".
//
// Outline:
//   1. special values (NA, NaN, infinities, zeros)
//   2. decimal exponent E and significant-digit count n of r = |x| from a scaled binary80
//      value: lambda = floor(log10_ref(r)), j = lambda - 14, sigma = r scaled by 10^-j in
//      binary80 (B(m) for |j| <= 27, the table P(j) for |j| >= 28), one more factor 10
//      when sigma < 10^14, N = nearest integer, E and n from the digits of N
//   3. fixed or scientific notation by comparing the two lengths
//   4. spelling from the exact decimal value of x, rounded correctly (ties to even) to
//      f fraction digits or to n significant digits, trailing zeros removed
//
// Host only. Integer arithmetic throughout except the binary64 log10 provider and an
// exact floor; no long double, no locale, no snprintf, no dependence on the
// floating-point control registers.
#include "real_label_text.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

#include "../elementary/elementary.h"
#include "binary80_soft.h"
#include "decimal_expansion.h"
#include "real_label_text_core.h"
#include "scale_powers.h"

namespace tnx_traj::labels {
namespace detail {
namespace {

// B(m), m = 0..27: the binary64 nearest to 10^m (ties to even). Exact for m <= 22.
constexpr double kPowerB[28] = {
    0x1.0000000000000p+0,  0x1.4000000000000p+3,  0x1.9000000000000p+6,
    0x1.f400000000000p+9,  0x1.3880000000000p+13, 0x1.86a0000000000p+16,
    0x1.e848000000000p+19, 0x1.312d000000000p+23, 0x1.7d78400000000p+26,
    0x1.dcd6500000000p+29, 0x1.2a05f20000000p+33, 0x1.74876e8000000p+36,
    0x1.d1a94a2000000p+39, 0x1.2309ce5400000p+43, 0x1.6bcc41e900000p+46,
    0x1.c6bf526340000p+49, 0x1.1c37937e08000p+53, 0x1.6345785d8a000p+56,
    0x1.bc16d674ec800p+59, 0x1.158e460913d00p+63, 0x1.5af1d78b58c40p+66,
    0x1.b1ae4d6e2ef50p+69, 0x1.0f0cf064dd592p+73, 0x1.52d02c7e14af6p+76,
    0x1.a784379d99db4p+79, 0x1.08b2a2c280291p+83, 0x1.4adf4b7320335p+86,
    0x1.9d971e4fe8402p+89,
};

constexpr uint64_t kTenPow14 = 100000000000000ull;
constexpr uint64_t kTenPow15 = 1000000000000000ull;
constexpr Binary80Bits kTen = b80_from_uint64(10);
constexpr Binary80Bits kTenPow14Binary80 = b80_from_uint64(kTenPow14);

enum class Kind { na, nan, pos_inf, neg_inf, zero, finite };

Kind classify(double x) {
    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof bits);
    const uint64_t exponent = (bits >> 52) & 0x7ff;
    const uint64_t fraction = bits & ((uint64_t{1} << 52) - 1);
    if (exponent == 0x7ff) {
        if (fraction == 0) return (bits >> 63) ? Kind::neg_inf : Kind::pos_inf;
        return (bits & 0xffffffffull) == 1954u ? Kind::na : Kind::nan;
    }
    if (exponent == 0 && fraction == 0) return Kind::zero;
    return Kind::finite;
}

bool sign_bit(double x) {
    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof bits);
    return (bits >> 63) != 0;
}

// E and n (step 2 of the outline) for r = |x| (positive, finite, nonzero).
bool exponent_and_digits(double r, ScalePowerSource powers, int32_t* E, int32_t* n) {
    // step 1: provisional exponent from the log10 provider (an exact floor)
    const double l = tnx_traj::elem::log10_ref(r, true);
    if (!(l > -400.0 && l < 400.0)) return false;
    const int lambda = static_cast<int>(std::floor(l));
    const int j = lambda - 14;

    // step 2: scaled value sigma
    const Binary80Bits rr = b80_from_binary64(r);
    Binary80Bits sigma{};
    if (j == 0) {
        sigma = rr;
    } else if (j >= 1 && j <= 27) {
        sigma = b80_div(rr, b80_from_binary64(kPowerB[j]));
    } else if (j <= -1 && j >= -27) {
        sigma = b80_mul(rr, b80_from_binary64(kPowerB[-j]));
    } else {
        Binary80Bits p{};
        if (powers == nullptr || !powers(j, &p) || (p.significand >> 63) == 0) return false;
        sigma = b80_div(rr, p);
    }

    // step 3: one more factor 10 below 10^14
    Binary80Bits tau = sigma;
    int j_adjusted = j;
    if (b80_less(sigma, kTenPow14Binary80)) {
        tau = b80_mul(sigma, kTen);
        j_adjusted = j - 1;
    }

    // step 4: nearest integer, ties to even
    uint64_t N = 0;
    if (!b80_round_to_integer(tau, &N)) return false;
    if (N < kTenPow14 || N > kTenPow15) return false;   // cannot happen

    // step 5: digits and trailing zeros of N
    int digits = 0;
    for (uint64_t v = N; v != 0; v /= 10) ++digits;
    int zeros = 0;
    for (uint64_t v = N; v % 10 == 0; v /= 10) ++zeros;
    *E = j_adjusted + digits - 1;
    *n = digits - zeros;
    return *n >= 1 && *n <= 15;
}

// Step 3: true for fixed notation (the fixed spelling is not longer than the scientific).
bool prefers_fixed(bool negative, int32_t E, int32_t n) {
    const int s = negative ? 1 : 0;
    const int integer_digits = E >= 0 ? E + 1 : 1;
    const int fraction_digits = n - E - 1 > 0 ? n - E - 1 : 0;
    const int fixed_length = s + integer_digits + fraction_digits + (fraction_digits > 0 ? 1 : 0);
    const int exponent_digits = (E >= 100 || E <= -100) ? 3 : 2;
    const int scientific_length = s + n + (n > 1 ? 1 : 0) + 2 + exponent_digits;
    return fixed_length <= scientific_length;
}

constexpr int kMaxText = 96;

struct TextBuffer {
    char c[kMaxText];
    int len = 0;
    bool put(char ch) {
        if (len >= kMaxText) return false;
        c[len++] = ch;
        return true;
    }
};

// Step 4, fixed notation: x rounded to f fraction digits, trailing fraction zeros and a
// bare point removed.
bool spell_fixed(const DecimalExpansion& dec, bool negative, int f, TextBuffer* t) {
    RoundedDecimal v{};
    if (!round_to_unit(dec, -f, &v)) return false;
    bool ok = true;
    if (negative) ok &= t->put('-');
    if (v.count == 0) return ok && t->put('0');   // not reachable (the value keeps n digits)
    if (v.point10 >= 0) {
        for (int i = 0; i <= v.point10; ++i) ok &= t->put(i < v.count ? static_cast<char>('0' + v.d[i]) : '0');
    } else {
        ok &= t->put('0');
    }
    // fraction digits up to the last nonzero digit (index count - 1)
    const int needed = v.count - 1 - v.point10;
    if (needed > f) return false;                  // rounding guarantees needed <= f
    if (needed > 0) {
        ok &= t->put('.');
        for (int k = 1; k <= needed; ++k) {
            const int i = v.point10 + k;
            ok &= t->put(i >= 0 && i < v.count ? static_cast<char>('0' + v.d[i]) : '0');
        }
    }
    return ok;
}

// Step 4, scientific notation: x rounded to n significant digits, trailing mantissa
// zeros and a bare point removed, exponent with sign and at least two digits.
bool spell_scientific(const DecimalExpansion& dec, bool negative, int n, TextBuffer* t) {
    RoundedDecimal v{};
    if (!round_to_unit(dec, dec.point10 - n + 1, &v)) return false;
    if (v.count == 0) return false;                // n >= 1 keeps the leading digit
    bool ok = true;
    if (negative) ok &= t->put('-');
    ok &= t->put(static_cast<char>('0' + v.d[0]));
    if (v.count > 1) {
        ok &= t->put('.');
        for (int i = 1; i < v.count; ++i) ok &= t->put(static_cast<char>('0' + v.d[i]));
    }
    ok &= t->put('e');
    int e = v.point10;
    ok &= t->put(e < 0 ? '-' : '+');
    if (e < 0) e = -e;
    char rev[8];
    int k = 0;
    do {
        rev[k++] = static_cast<char>('0' + e % 10);
        e /= 10;
    } while (e != 0);
    if (k < 2) rev[k++] = '0';
    while (k > 0) ok &= t->put(rev[--k]);
    return ok;
}

bool assign(std::string* out, const char* s, size_t len) {
    if (out == nullptr) return true;
    try {
        out->assign(s, len);
    } catch (...) {
        out->clear();
        return false;
    }
    return true;
}

}  // namespace

double b_power(int m) {
    return m >= 0 && m <= 27 ? kPowerB[m] : 0.0;
}

bool spell_fixed_text(double x, int f, std::string* out) {
    if (out != nullptr) out->clear();
    if (classify(x) != Kind::finite || f < 0) return false;
    DecimalExpansion dec;
    if (!expand_binary64(std::fabs(x), &dec)) return false;
    TextBuffer t;
    if (!spell_fixed(dec, sign_bit(x), f, &t)) return false;
    return assign(out, t.c, static_cast<size_t>(t.len));
}

bool spell_scientific_text(double x, int n, std::string* out) {
    if (out != nullptr) out->clear();
    if (classify(x) != Kind::finite || n < 1) return false;
    DecimalExpansion dec;
    if (!expand_binary64(std::fabs(x), &dec)) return false;
    TextBuffer t;
    if (!spell_scientific(dec, sign_bit(x), n, &t)) return false;
    return assign(out, t.c, static_cast<size_t>(t.len));
}

bool real_label_form_with(double x, ScalePowerSource powers, RealLabelForm* form) {
    if (classify(x) != Kind::finite) return false;
    const double r = std::fabs(x);
    int32_t E = 0, n = 0;
    if (!exponent_and_digits(r, powers, &E, &n)) return false;
    if (form != nullptr) {
        form->decimal_exponent = E;
        form->significant_digits = n;
        form->scientific = !prefers_fixed(sign_bit(x), E, n);
    }
    return true;
}

bool real_label_text_with(double x, ScalePowerSource powers, std::string* out) {
    if (out != nullptr) out->clear();
    switch (classify(x)) {
        case Kind::na: return false;
        case Kind::nan: return assign(out, "NaN", 3);
        case Kind::pos_inf: return assign(out, "Inf", 3);
        case Kind::neg_inf: return assign(out, "-Inf", 4);
        case Kind::zero: return assign(out, "0", 1);
        case Kind::finite: break;
    }
    const bool negative = sign_bit(x);
    const double r = std::fabs(x);
    int32_t E = 0, n = 0;
    if (!exponent_and_digits(r, powers, &E, &n)) return false;
    DecimalExpansion dec;
    if (!expand_binary64(r, &dec)) return false;
    TextBuffer t;
    bool ok = false;
    if (prefers_fixed(negative, E, n)) {
        const int f = n - E - 1 > 0 ? n - E - 1 : 0;
        ok = spell_fixed(dec, negative, f, &t);
    } else {
        ok = spell_scientific(dec, negative, n, &t);
    }
    if (!ok) return false;
    return assign(out, t.c, static_cast<size_t>(t.len));
}

}  // namespace detail

bool real_label_text(double x, std::string* out) {
    return detail::real_label_text_with(x, &detail::scale_power, out);
}

bool real_label_form(double x, RealLabelForm* form) {
    return detail::real_label_form_with(x, &detail::scale_power, form);
}

}  // namespace tnx_traj::labels
