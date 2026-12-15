// NumPy RandomState normal-stream compatibility for native DPT.
// The 53-bit uniform and the polar normal transform follow the public
// NumPy 2.5.3 legacy RandomState contract (NumPy, BSD-3-Clause; license texts in
// THIRD_PARTY_NOTICES and tenex/csrc/third_party/numpy_random/), on the
// MT19937 generator of ../../mt19937.h.
// No Python RNG or external solver is called.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../../mt19937.h"

#ifndef DPT_LOG_NEAR_FMA
#define DPT_LOG_NEAR_FMA 1
#endif

#if defined(__CUDACC__)
#define DPT_HD __host__ __device__
#else
#define DPT_HD
#endif

namespace tenex_dpt_rng {

struct LogData {
    double ln2hi, ln2lo;
    double poly1[11], poly[5];
    struct Pair { double first, second; } tab[128], tab2[128];
};
static const LogData host_log_data =
#include "arm_log_data.inc"
;
#if defined(__CUDACC__)
static __device__ __constant__ LogData device_log_data =
#include "arm_log_data.inc"
;
#endif

DPT_HD inline std::uint64_t bits(double value) {
#if defined(__CUDA_ARCH__)
    return static_cast<std::uint64_t>(__double_as_longlong(value));
#else
    std::uint64_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
#endif
}

DPT_HD inline double from_bits(std::uint64_t value) {
#if defined(__CUDA_ARCH__)
    return __longlong_as_double(static_cast<long long>(value));
#else
    double result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
#endif
}

DPT_HD inline double multiply_add(double a, double b, double c, bool fused) {
    return fused ? fma(a, b, c) : a * b + c;
}

// Arm log, N=128, polynomial orders 6 and 12, with explicit contraction.
// This is limited to finite positive arguments used by the polar transform.
// Copyright (c) 2018-2025, Arm Limited. SPDX-License-Identifier: MIT
DPT_HD inline double arm_log(double x, bool fused) {
#if defined(__CUDA_ARCH__)
    const LogData& table = device_log_data;
#else
    const LogData& table = host_log_data;
#endif
    const double* B = table.poly1;
    const double* A = table.poly;
    std::uint64_t ix = bits(x);
    if (ix - bits(1.0 - 0x1p-4) < bits(1.0 + 0x1.09p-4) - bits(1.0 - 0x1p-4)) {
        fused = fused && DPT_LOG_NEAR_FMA;
        if (x == 1.0) return 0.0;
        const double r = x - 1.0, r2 = r * r, r3 = r * r2;
        double p = multiply_add(r, B[8], B[7], fused);
        p = multiply_add(r2, B[9], p, fused);
        p = multiply_add(r3, B[10], p, fused);
        double q = multiply_add(r, B[5], B[4], fused);
        q = multiply_add(r2, B[6], q, fused);
        q = multiply_add(r3, p, q, fused);
        double y = multiply_add(r, B[2], B[1], fused);
        y = multiply_add(r2, B[3], y, fused);
        y = multiply_add(r3, q, y, fused);
        double w = r * 0x1p27;
        const double rhi = (r + w) - w, rlo = r - rhi;
        w = rhi * rhi * B[0];
        const double hi = r + w;
        double lo = (r - hi) + w;
        lo = multiply_add(B[0] * rlo, rhi + r, lo, fused);
        return multiply_add(r3, y, lo, fused) + hi;
    }
    if ((ix >> 52) == 0) {
        ix = bits(x * 0x1p52) - (52ULL << 52);
    }
    const std::uint64_t tmp = ix - 0x3fe6000000000000ULL;
    const int i = (tmp >> 45) % 128;
    const double kd = static_cast<double>(static_cast<std::int64_t>(tmp) >> 52);
    const double z = from_bits(ix - (tmp & (0xfffULL << 52)));
    const double invc = table.tab[i].first, logc = table.tab[i].second;
    const double r = fused ? fma(z, invc, -1.0)
        : ((z - table.tab2[i].first) - table.tab2[i].second) * invc;
    const double w = multiply_add(kd, table.ln2hi, logc, fused);
    const double hi = w + r;
    const double lo = multiply_add(kd, table.ln2lo, (w - hi) + r, fused);
    const double r2 = r * r;
    const double p = multiply_add(r, A[4], A[3], fused);
    const double q = multiply_add(r2, p, multiply_add(r, A[2], A[1], fused), fused);
    return multiply_add(r * r2, q, multiply_add(r2, A[0], lo, fused), fused) + hi;
}

class RandomState {
public:
    DPT_HD explicit RandomState(std::uint32_t seed) { tenex_mt19937::seed_words(seed, state_); }
    DPT_HD std::uint32_t next_uint32() { return tenex_mt19937::next(state_, position_); }
    DPT_HD double uniform() {
        const std::uint32_t a = next_uint32() >> 5;
        const std::uint32_t b = next_uint32() >> 6;
        return (static_cast<double>(a) * 67108864.0 + b) / 9007199254740992.0;
    }
    DPT_HD double normal(int log_mode) {
        if (has_normal_) {
            has_normal_ = false;
            return cached_normal_;
        }
        double x1, x2, radius;
        do {
            x1 = 2.0 * uniform() - 1.0;
            x2 = 2.0 * uniform() - 1.0;
            radius = x1 * x1 + x2 * x2;
        } while (radius >= 1.0 || radius == 0.0);
        const double logarithm = log_mode == 0 ? log(radius) : arm_log(radius, log_mode == 2);
        const double factor = sqrt((-2.0 * logarithm) / radius);
        cached_normal_ = factor * x1;
        has_normal_ = true;
        return factor * x2;
    }
private:
    std::uint32_t state_[tenex_mt19937::kDegree];
    int position_ = tenex_mt19937::kDegree;
    bool has_normal_ = false;
    double cached_normal_ = 0.0;
};

}  // namespace tenex_dpt_rng
#undef DPT_HD
