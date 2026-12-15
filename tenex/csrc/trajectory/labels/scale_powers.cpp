// Accessor for the binary80 powers of ten P(j) of the numeric label formatting.
//
// The values are the data file scale_powers_binary80.inc (one initializer per k,
// k = kScalePowerFirst..kScalePowerLast): each entry is 10^k rounded once to binary80.
#include "scale_powers.h"

namespace tnx_traj::labels::detail {
namespace {

constexpr Binary80Bits kScalePowers[] = {
#include "scale_powers_binary80.inc"
};

constexpr int kScalePowerCount = kScalePowerLast - kScalePowerFirst + 1;
static_assert(sizeof(kScalePowers) / sizeof(kScalePowers[0]) == kScalePowerCount,
              "the powers-of-ten data file must hold one entry per k");

constexpr bool all_normalized() {
    for (int i = 0; i < kScalePowerCount; ++i) {
        if ((kScalePowers[i].significand >> 63) == 0) return false;
    }
    return true;
}
static_assert(all_normalized(), "every significand must carry its integer bit");

constexpr bool exponents_increase() {
    // 10^(k+1) / 10^k = 10 lies in [8, 16): the binary exponent grows by 3 or 4 per step.
    for (int i = 1; i < kScalePowerCount; ++i) {
        const int32_t step = kScalePowers[i].exponent - kScalePowers[i - 1].exponent;
        if (step != 3 && step != 4) return false;
    }
    return true;
}
static_assert(exponents_increase(), "entries must be in increasing order of k");

}  // namespace

bool scale_power(int j, Binary80Bits* out) {
    if (j < kScalePowerFirst || j > kScalePowerLast) return false;
    if (out != nullptr) *out = kScalePowers[j - kScalePowerFirst];
    return true;
}

}  // namespace tnx_traj::labels::detail
