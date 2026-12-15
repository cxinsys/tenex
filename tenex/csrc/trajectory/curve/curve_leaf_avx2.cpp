// AVX2 form of the leaf candidates of the host projection (curve_leaf.h, curve_leaf_impl.h).
// The target is selected by pragma, so the file compiles with the common flags
// (-ffp-contract=off: no fused multiply-add); it runs only when the CPU has the instruction
// set. System and project headers come first, so that only this file's kernels get the target
// attribute. On other hosts, and with TNX_DISABLE_X86_SIMD, the file is empty.
#include "curve_leaf.h"

#if defined(TNX_CURVE_LEAF_X86)
#include <cstdint>
#include <immintrin.h>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("avx2")
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#endif

namespace tnx_traj::curve::leaf::avx2 {

struct Ops {
    using D = __m256d;
    using M = __m256d;
    static constexpr int W = 4;
    static D set1(double v) { return _mm256_set1_pd(v); }
    static D zero() { return _mm256_setzero_pd(); }
    static D iota() { return _mm256_set_pd(3.0, 2.0, 1.0, 0.0); }
    static D load(const double* p) { return _mm256_loadu_pd(p); }
    static void store(double* p, D v) { _mm256_storeu_pd(p, v); }
    static D add(D a, D b) { return _mm256_add_pd(a, b); }
    static D sub(D a, D b) { return _mm256_sub_pd(a, b); }
    static D mul(D a, D b) { return _mm256_mul_pd(a, b); }
    static D div(D a, D b) { return _mm256_div_pd(a, b); }
    static M gt(D a, D b) { return _mm256_cmp_pd(a, b, _CMP_GT_OQ); }
    static M lt(D a, D b) { return _mm256_cmp_pd(a, b, _CMP_LT_OQ); }
    static M eq(D a, D b) { return _mm256_cmp_pd(a, b, _CMP_EQ_OQ); }
    static M or_(M a, M b) { return _mm256_or_pd(a, b); }
    static M and_(M a, M b) { return _mm256_and_pd(a, b); }
    static M all_true() { return _mm256_castsi256_pd(_mm256_set1_epi64x(-1)); }
    static M not_(M a) { return _mm256_xor_pd(a, all_true()); }
    static bool any(M m) { return _mm256_movemask_pd(m) != 0; }
    static bool all(M m) { return _mm256_movemask_pd(m) == 0xf; }
    static D blend(D a, D b, M m) { return _mm256_blendv_pd(a, b, m); }   // m ? b : a
};

}  // namespace tnx_traj::curve::leaf::avx2

#include "curve_leaf_impl.h"

namespace tnx_traj::curve::leaf {
const Kernels kAvx2 = {&vector_form::evaluate<avx2::Ops>, "avx2"};
}  // namespace tnx_traj::curve::leaf

#if defined(__clang__)
#pragma clang attribute pop
#endif
#endif  // TNX_CURVE_LEAF_X86
