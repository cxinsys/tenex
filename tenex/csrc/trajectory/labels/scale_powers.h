// Binary80 powers of ten P(j) read by the numeric label formatting. The values are data:
// see the header of scale_powers_binary80.inc for their origin.
#pragma once
#include <cstdint>

namespace tnx_traj::labels::detail {

struct Binary80Bits {
    uint64_t significand;   // explicit integer bit (bit 63 set)
    int32_t exponent;       // unbiased, value = significand * 2^(exponent - 63)
};
constexpr int kScalePowerFirst = -345;
constexpr int kScalePowerLast = 300;

// P(j) for kScalePowerFirst <= j <= kScalePowerLast, false otherwise.
// The formatter reads it only for -338 <= j <= -28 and 28 <= j <= 294.
bool scale_power(int j, Binary80Bits* out);

}  // namespace tnx_traj::labels::detail
