// AVX2 form of the cluster scan of the Hartigan-Wong optimal-transfer step
// (hartigan_wong_kmeans.cpp, kmeans_scan.h). Four clusters at a time: their
// squared distances (the subtractions, squares and additions of
// squared_distance in dimension order, one rounding each) and their tests
// against the cost at the start of the group are evaluated together; from the
// first cluster that passes, the group is tested one cluster at a time with the
// cost as it changes. The tests and their results are those of the scan one
// cluster at a time. The target is selected by pragma; this file runs only when
// the CPU has AVX2. System and project headers come first, so that only this
// file's functions get the target attribute. On other hosts, and with
// TNX_DISABLE_X86_SIMD, the file is empty. Compile with -ffp-contract=off.
#if (defined(__x86_64__) || defined(__i386__)) && !defined(TNX_DISABLE_X86_SIMD) && !defined(_MSC_VER)
#include <cstdint>
#include <immintrin.h>

#include "kmeans_scan.h"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("avx2")
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#endif

namespace tnx_traj::kmeans::scan {

void scan_clusters_avx2(const double* xi, int64_t d, const double* ct, const double* add, int64_t k,
                        int64_t a, int64_t b, int64_t* candidate, double* cost) {
    int64_t l0 = 0;
    alignas(32) double dist[4];
    for (; l0 + 4 <= k; l0 += 4) {
        __m256d s = _mm256_setzero_pd();
        for (int64_t j = 0; j < d; ++j) {
            const __m256d diff = _mm256_sub_pd(_mm256_set1_pd(xi[j]), _mm256_loadu_pd(ct + j * k + l0));
            s = _mm256_add_pd(s, _mm256_mul_pd(diff, diff));
        }
        const __m256d threshold = _mm256_div_pd(_mm256_set1_pd(*cost), _mm256_loadu_pd(add + l0));
        int mask = _mm256_movemask_pd(_mm256_cmp_pd(s, threshold, _CMP_LT_OQ));
        if (a >= l0 && a < l0 + 4) mask &= ~(1 << (a - l0));
        if (b >= l0 && b < l0 + 4) mask &= ~(1 << (b - l0));
        if (mask == 0) continue;
        _mm256_store_pd(dist, s);
        int first = 0;
        while (((mask >> first) & 1) == 0) ++first;
        for (int t = first; t < 4; ++t) {
            const int64_t l = l0 + t;
            if (l == a || l == b) continue;
            if (dist[t] < *cost / add[l]) {
                *candidate = l;
                *cost = dist[t] * add[l];
            }
        }
    }
    for (int64_t l = l0; l < k; ++l) {
        if (l == a || l == b) continue;
        double sum = 0.0;
        for (int64_t j = 0; j < d; ++j) {
            const double diff = xi[j] - ct[j * k + l];
            sum = sum + diff * diff;
        }
        if (sum < *cost / add[l]) {
            *candidate = l;
            *cost = sum * add[l];
        }
    }
}

}  // namespace tnx_traj::kmeans::scan

#if defined(__clang__)
#pragma clang attribute pop
#endif

#endif  // x86 with the vector kernels enabled
