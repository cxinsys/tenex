// The binary32 value of a binary64 value as IEEE 754 rounds it to nearest with ties to even, for the
// coordinates that the Annoy index stores: +-infinity from the midpoint of FLT_MAX and 2^128 on in
// magnitude, FLT_MAX between FLT_MAX and that midpoint, and the conversion of C++ inside the binary32
// range (a C++ conversion of a finite value outside it is undefined).
//
// Host and device, never throws.
#pragma once

#include <cfloat>
#include <limits>

#if defined(__CUDACC__)
#define TNX_BINARY32_HD __host__ __device__
#else
#define TNX_BINARY32_HD
#endif

namespace tnx_traj::mgraph {

TNX_BINARY32_HD inline float to_binary32(double x) {
    constexpr double overflow = 0x1.ffffffp+127;   // 2^128 - 2^103, which rounds to 2^128 (FLT_MAX is odd)
    if (x >= overflow) return std::numeric_limits<float>::infinity();
    if (x <= -overflow) return -std::numeric_limits<float>::infinity();
    if (x > static_cast<double>(FLT_MAX)) return FLT_MAX;
    if (x < -static_cast<double>(FLT_MAX)) return -FLT_MAX;
    return static_cast<float>(x);
}

}  // namespace tnx_traj::mgraph

#undef TNX_BINARY32_HD
