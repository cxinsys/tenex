// AVX2 forms of the kernels of soft_window.cpp. distances: four points at a time, each
// with the FMA chain over the two coordinates from +0, the store fma(acc, 1, +0), the
// doubling and (norm_x + norm_c) - twice of the portable loop (one rounding each).
// column_products: the two rows of X P side by side, each with its own FMA chain. The target is
// selected by pragma; this file runs only when the CPU has AVX2 and FMA. System and
// project headers come first, so that only this file's functions get the target
// attribute. On other hosts, and with TNX_DISABLE_X86_SIMD, the file is empty. Compile
// with -ffp-contract=off.
#if (defined(__x86_64__) || defined(__i386__)) && !defined(TNX_DISABLE_X86_SIMD) && !defined(_MSC_VER)
#include <cmath>
#include <cstdint>
#include <immintrin.h>

#include "soft_window.h"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("avx2,fma")
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to = function)
#endif

namespace tnx_traj::ppt::window {

void distances_avx2(double x0, double x1, double norm_x, const double* c0, const double* c1,
                    const double* norm_c, int64_t count, double* out) {
    const __m256d nx = _mm256_set1_pd(norm_x);
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d zero = _mm256_setzero_pd();
    const __m256d two = _mm256_set1_pd(2.0);
    const __m256d xv0 = _mm256_set1_pd(x0), xv1 = _mm256_set1_pd(x1);
    int64_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const __m256d acc = _mm256_fmadd_pd(xv1, _mm256_loadu_pd(c1 + i), _mm256_fmadd_pd(xv0, _mm256_loadu_pd(c0 + i), zero));
        const __m256d twice = _mm256_mul_pd(two, _mm256_fmadd_pd(acc, one, zero));
        _mm256_storeu_pd(out + i, _mm256_sub_pd(_mm256_add_pd(nx, _mm256_loadu_pd(norm_c + i)), twice));
    }
    for (; i < count; ++i) {
        const double acc = std::fma(x1, c1[i], std::fma(x0, c0[i], 0.0));
        const double twice = 2.0 * std::fma(acc, 1.0, 0.0);
        out[i] = (norm_x + norm_c[i]) - twice;
    }
}

void column_products_avx2(const double* X, int64_t r0, const int32_t* rows, const double* p, int64_t count,
                          const int64_t* panels, double* out) {
    int64_t q = 0;
    for (const int64_t* pp = panels; q < count; ++pp) {
        const int64_t pe = pp[1];
        if (r0 + rows[q] >= pe) continue;
        __m128d acc = _mm_setzero_pd();
        for (; q < count && r0 + rows[q] < pe; ++q)
            acc = _mm_fmadd_pd(_mm_loadu_pd(X + (r0 + rows[q]) * 2), _mm_set1_pd(p[q]), acc);
        _mm_storeu_pd(out, _mm_fmadd_pd(acc, _mm_set1_pd(1.0), _mm_loadu_pd(out)));
    }
}

}  // namespace tnx_traj::ppt::window

#if defined(__clang__)
#pragma clang attribute pop
#endif

#endif  // x86 with the vector kernels enabled
