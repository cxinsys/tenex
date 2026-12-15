/* AVX2 + FMA forms of the dense CPU loops of the Arnaud replay (cpu_vector.h).
 * Lane i of a vector holds one element and gets the operations of the scalar
 * function of openblas_order.h in the same order: vfmadd is the fma() of the
 * scalar code, every other operation is rounded separately. The target is
 * selected by pragma, so the file compiles with the common flags; it runs only
 * when the CPU has AVX2 and FMA. System and project headers come first, so
 * that only this file's functions get the target attribute. On other hosts,
 * and with TNX_DISABLE_X86_SIMD, the file is empty.
 * Compile with -ffp-contract=off.
 */
#if (defined(__x86_64__) || defined(__i386__)) && !defined(TNX_DISABLE_X86_SIMD) && !defined(_MSC_VER)
#include <cstdint>
#include <immintrin.h>

#include "cpu_vector.h"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("avx2,fma")
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to = function)
#endif

namespace tnx_dpt {
namespace cpu_vector {
namespace {

// (l2 + l0) + (l3 + l1), as ob_reduce_four_lanes.
double reduce_four(__m256d v) {
    alignas(32) double lanes[4];
    _mm256_store_pd(lanes, v);
    const double first = lanes[2] + lanes[0];
    const double second = lanes[3] + lanes[1];
    return first + second;
}

void gemv_t_group4(const double *a, std::int64_t lda, int count, const double *x, std::int64_t begin,
                   std::int64_t size, double *out, std::int64_t out_stride) {
    int c = 0;
    for (; c + 4 <= count; c += 4) {
        const double *c0 = a + lda * c, *c1 = c0 + lda, *c2 = c1 + lda, *c3 = c2 + lda;
        __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
        for (std::int64_t row = begin; row < begin + size; row += 4) {
            const __m256d xv = _mm256_loadu_pd(x + row);
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(c0 + row), xv, s0);
            s1 = _mm256_fmadd_pd(_mm256_loadu_pd(c1 + row), xv, s1);
            s2 = _mm256_fmadd_pd(_mm256_loadu_pd(c2 + row), xv, s2);
            s3 = _mm256_fmadd_pd(_mm256_loadu_pd(c3 + row), xv, s3);
        }
        out[out_stride * c] = reduce_four(s0);
        out[out_stride * (c + 1)] = reduce_four(s1);
        out[out_stride * (c + 2)] = reduce_four(s2);
        out[out_stride * (c + 3)] = reduce_four(s3);
    }
    for (; c < count; ++c) {
        const double *column = a + lda * c;
        __m256d s = _mm256_setzero_pd();
        for (std::int64_t row = begin; row < begin + size; row += 4)
            s = _mm256_fmadd_pd(_mm256_loadu_pd(column + row), _mm256_loadu_pd(x + row), s);
        out[out_stride * c] = reduce_four(s);
    }
}

// ob_gemv_n_subtract_row for the 4 rows at a + r (main rows).
inline __m256d subtract4(const double *a, std::int64_t lda, int cols, const double *x, __m256d y) {
    const __m256d minus_one = _mm256_set1_pd(-1.0);
    int col = 0;
    for (; col + 4 <= cols; col += 4) {
        __m256d group = _mm256_mul_pd(_mm256_loadu_pd(a + lda * (col + 1)), _mm256_set1_pd(x[col + 1]));
        group = _mm256_fmadd_pd(_mm256_loadu_pd(a + lda * col), _mm256_set1_pd(x[col]), group);
        group = _mm256_fmadd_pd(_mm256_loadu_pd(a + lda * (col + 2)), _mm256_set1_pd(x[col + 2]), group);
        group = _mm256_fmadd_pd(_mm256_loadu_pd(a + lda * (col + 3)), _mm256_set1_pd(x[col + 3]), group);
        y = _mm256_fmadd_pd(group, minus_one, y);
    }
    if (cols - col >= 2) {
        __m256d group = _mm256_mul_pd(_mm256_loadu_pd(a + lda * (col + 1)), _mm256_set1_pd(x[col + 1]));
        group = _mm256_fmadd_pd(_mm256_loadu_pd(a + lda * col), _mm256_set1_pd(x[col]), group);
        y = _mm256_fmadd_pd(group, minus_one, y);
        col += 2;
    }
    if (col < cols) {
        const double scaled = -x[col];
        const __m256d product = _mm256_mul_pd(_mm256_loadu_pd(a + lda * col), _mm256_set1_pd(scaled));
        y = _mm256_add_pd(y, product);
    }
    return y;
}

void gemv_n_subtract_rows(const double *a, std::int64_t lda, int cols, const double *x, std::int64_t r0,
                          std::int64_t r1, double *y) {
    for (std::int64_t r = r0; r < r1; r += 4)
        _mm256_storeu_pd(y + r, subtract4(a + r, lda, cols, x, _mm256_loadu_pd(y + r)));
}

// ob_gemv_n_row for the 4 rows at a + r (main rows).
inline __m256d row4(const double *a, std::int64_t lda, int cols, const double *x) {
    __m256d sum = _mm256_setzero_pd();
    int col = 0;
    for (; col + 4 <= cols; col += 4) {
        __m256d group = _mm256_mul_pd(_mm256_loadu_pd(a + lda * (col + 1)), _mm256_set1_pd(x[col + 1]));
        group = _mm256_fmadd_pd(_mm256_loadu_pd(a + lda * col), _mm256_set1_pd(x[col]), group);
        group = _mm256_fmadd_pd(_mm256_loadu_pd(a + lda * (col + 2)), _mm256_set1_pd(x[col + 2]), group);
        group = _mm256_fmadd_pd(_mm256_loadu_pd(a + lda * (col + 3)), _mm256_set1_pd(x[col + 3]), group);
        sum = _mm256_add_pd(group, sum);
    }
    if (col + 2 <= cols) {
        __m256d group = _mm256_mul_pd(_mm256_loadu_pd(a + lda * (col + 1)), _mm256_set1_pd(x[col + 1]));
        group = _mm256_fmadd_pd(_mm256_loadu_pd(a + lda * col), _mm256_set1_pd(x[col]), group);
        sum = _mm256_add_pd(group, sum);
        col += 2;
    }
    if (col < cols) sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_loadu_pd(a + lda * col), _mm256_set1_pd(x[col])));
    return sum;
}

void restart_rows(double *v, std::int64_t n, int kev, int kplusp, const double *q, int ldq, bool beta,
                  double h_kev, double sigma, double *resid, std::int64_t r0, std::int64_t r1) {
    const int np = kplusp - kev;
    for (std::int64_t r = r0; r < r1; r += 4) {
        double *vr = v + r;
        __m256d extra = _mm256_setzero_pd();
        if (beta) extra = row4(vr, n, kplusp, q + ldq * kev);
        for (int i = 0; i < kev; ++i)
            _mm256_storeu_pd(vr + n * (kplusp - i - 1), row4(vr, n, kplusp - i, q + ldq * (kev - i - 1)));
        for (int i = 0; i < kev; ++i) _mm256_storeu_pd(vr + n * i, _mm256_loadu_pd(vr + n * (np + i)));
        if (beta) _mm256_storeu_pd(vr + n * kev, extra);
        __m256d rv = _mm256_mul_pd(_mm256_loadu_pd(resid + r), _mm256_set1_pd(sigma));
        if (beta) rv = _mm256_fmadd_pd(_mm256_set1_pd(h_kev), _mm256_loadu_pd(vr + n * kev), rv);
        _mm256_storeu_pd(resid + r, rv);
    }
}

}  // namespace

const Kernels kAvx2Kernels = {&gemv_t_group4, &gemv_n_subtract_rows, &restart_rows};

}  // namespace cpu_vector
}  // namespace tnx_dpt

#if defined(__clang__)
#pragma clang attribute pop
#endif

#endif  // x86 with the vector kernels enabled
