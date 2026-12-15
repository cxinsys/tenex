// Host accumulator with x87 binary80 rounding on every platform. Where long double
// is the x87 binary80 format (64-bit significand) ReferenceFloat is long double;
// elsewhere, or with TNX_FORCE_PORTABLE_FLOAT80, it is the integer binary80
// arithmetic of trajectory/curve/curve_ext80.h and dpt_arnaud/f80.h, selected at
// build time. Inputs to this wrapper are binary64 values or small exact counts.
#pragma once
#include <cfloat>
#include <type_traits>
#include "trajectory/curve/curve_ext80.h"
#include "dpt_arnaud/f80.h"

namespace tnx_cpu {
class SoftwareFloat80 {
    using Value = tnx_traj::curve::Ext80;
    Value value_ = tnx_traj::curve::ext80_zero();
    explicit SoftwareFloat80(Value value) : value_(value) {}
public:
    SoftwareFloat80() = default;
    template<class T, typename std::enable_if<std::is_arithmetic<T>::value, int>::type = 0>
    SoftwareFloat80(T value) : value_(tnx_traj::curve::detail::from_double(static_cast<double>(value), false)) {}
    explicit operator double() const { return tnx_traj::curve::detail::to_double(value_); }
    friend SoftwareFloat80 operator+(SoftwareFloat80 a, SoftwareFloat80 b) {
        return SoftwareFloat80(tnx_traj::curve::detail::add(a.value_, b.value_));
    }
    friend SoftwareFloat80 operator-(SoftwareFloat80 a, SoftwareFloat80 b) {
        return SoftwareFloat80(tnx_traj::curve::detail::subtract(a.value_, b.value_));
    }
    friend SoftwareFloat80 operator/(SoftwareFloat80 a, SoftwareFloat80 b) {
        return SoftwareFloat80(tnx_traj::curve::detail::divide(a.value_, b.value_));
    }
    friend SoftwareFloat80 operator*(SoftwareFloat80 a, SoftwareFloat80 b) {
        using namespace tnx_traj::curve::detail;
        if (is_nan(a.value_) || is_nan(b.value_))
            return SoftwareFloat80(propagate_nan(a.value_, b.value_));
        const bool sign = sign_of(a.value_) != sign_of(b.value_);
        if (is_inf(a.value_) || is_inf(b.value_)) {
            if (true_zero(a.value_) || true_zero(b.value_)) return SoftwareFloat80(indefinite());
            return SoftwareFloat80(make(sign, k_max_exponent, k_integer_bit));
        }
        if (true_zero(a.value_) || true_zero(b.value_)) return SoftwareFloat80(make(sign, 0, 0));
        const auto result = tnx_dpt::f80_mul(
            {a.value_.significand, exponent_of(a.value_) - k_bias},
            {b.value_.significand, exponent_of(b.value_) - k_bias});
        return SoftwareFloat80(make(sign, result.e + k_bias, result.m));
    }
    SoftwareFloat80& operator+=(SoftwareFloat80 value) { *this = *this + value; return *this; }
    friend bool operator>(SoftwareFloat80 a, SoftwareFloat80 b) {
        using namespace tnx_traj::curve::detail;
        if (is_nan(a.value_) || is_nan(b.value_)) return false;
        if (true_zero(a.value_) && true_zero(b.value_)) return false;
        if (sign_of(a.value_) != sign_of(b.value_)) return !sign_of(a.value_);
        const auto ea = exponent_of(a.value_), eb = exponent_of(b.value_);
        const bool greater = ea == eb ? a.value_.significand > b.value_.significand : ea > eb;
        const bool equal = ea == eb && a.value_.significand == b.value_.significand;
        return sign_of(a.value_) ? !greater && !equal : greater;
    }
};

#if LDBL_MANT_DIG == 64 && !defined(TNX_FORCE_PORTABLE_FLOAT80)
using ReferenceFloat = long double;
constexpr bool native_float80 = true;
#else
using ReferenceFloat = SoftwareFloat80;
constexpr bool native_float80 = false;
#endif
}
