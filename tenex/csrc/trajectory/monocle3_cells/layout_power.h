// Positive normal distances raised to the UMAP curve exponent.
// Adapted from Arm Optimized Routines math/powf.c and powf_log2_data.c.
// Copyright (c) 2017-2026, Arm Limited. MIT License.
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once
#include "../../pseudotime_common.h"

namespace tnx_traj::mcells {
inline float layout_power(float distance, float exponent) {
#if defined(__APPLE__)
    // The layout updates are sequential. One ulp in powf can change every
    // later coordinate. Use the same log2 and exp2 rounding as the reference.
    if (!std::isnormal(distance) || distance <= 0 || !std::isfinite(exponent))
        return std::pow(distance, exponent);
    static constexpr double table[16][2] = {
  { 0x1.661ec79f8f3bep+0, -0x1.efec65b963019p-2 },
  { 0x1.571ed4aaf883dp+0, -0x1.b0b6832d4fca4p-2 },
  { 0x1.49539f0f010bp+0, -0x1.7418b0a1fb77bp-2 },
  { 0x1.3c995b0b80385p+0, -0x1.39de91a6dcf7bp-2 },
  { 0x1.30d190c8864a5p+0, -0x1.01d9bf3f2b631p-2 },
  { 0x1.25e227b0b8eap+0, -0x1.97c1d1b3b7afp-3 },
  { 0x1.1bb4a4a1a343fp+0, -0x1.2f9e393af3c9fp-3 },
  { 0x1.12358f08ae5bap+0, -0x1.960cbbf788d5cp-4 },
  { 0x1.0953f419900a7p+0, -0x1.a6f9db6475fcep-5 },
  { 0x1p+0, 0x0p+0 },
  { 0x1.e608cfd9a47acp-1, 0x1.338ca9f24f53dp-4 },
  { 0x1.ca4b31f026aap-1, 0x1.476a9543891bap-3 },
  { 0x1.b2036576afce6p-1, 0x1.e840b4ac4e4d2p-3 },
  { 0x1.9c2d163a1aa2dp-1, 0x1.40645f0c6651cp-2 },
  { 0x1.886e6037841edp-1, 0x1.88e9c2c1b9ff8p-2 },
  { 0x1.767dcf5534862p-1, 0x1.ce0a44eb17bccp-2 },
    };
    uint32_t bits;
    std::memcpy(&bits, &distance, sizeof bits);
    const uint32_t offset = bits - 0x3f330000u;
    const auto& entry = table[(offset >> 19) & 15];
    const uint32_t top = offset & 0xff800000u;
    bits -= top;
    float reduced;
    std::memcpy(&reduced, &bits, sizeof bits);
    const double r = std::fma(double(reduced), entry[0], -1.);
    const double r2 = r * r;
    const double a = std::fma(0x1.27616c9496e0bp-2, r, -0x1.71969a075c67ap-2);
    const double b = std::fma(0x1.ec70a6ca7baddp-2, r, -0x1.7154748bef6c8p-1);
    const double c = std::fma(0x1.71547652ab82bp0, r, entry[1] + (int32_t(top) >> 23));
    const double power = exponent * std::fma(a, r2 * r2, std::fma(b, r2, c));
    if (power >= 128 || power <= -150) return std::pow(distance, exponent);
    constexpr double shift = 0x1.8p47;
    const double scaled = power + shift;
    const uint64_t k = tnx_pt::f64_as_u64(scaled);
    const double factor = tnx_pt::u64_as_f64(tnx_pt::exp2f_tab(k & 31) + (k << 47));
    const double t = power - (scaled - shift);
    const double hi = std::fma(0x1.c6af84b912394p-5, t, 0x1.ebfce50fac4f3p-3);
    const double lo = std::fma(0x1.62e42ff0c52d6p-1, t, 1.);
    return static_cast<float>(factor * std::fma(hi, t*t, lo));
#else
    return std::pow(distance, exponent);
#endif
}
}  // namespace tnx_traj::mcells
