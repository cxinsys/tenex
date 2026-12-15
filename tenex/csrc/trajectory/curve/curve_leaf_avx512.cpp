// AVX-512 form of the leaf candidates of the host projection (curve_leaf.h, curve_leaf_impl.h).
// The target is selected by pragma, so the file compiles with the common flags
// (-ffp-contract=off: no fused multiply-add); it runs only when the CPU has the instruction
// set. System and project headers come first, so that only this file's kernels get the target
// attribute. On other hosts, and with TNX_DISABLE_X86_SIMD, the file is empty.
#include "curve_leaf.h"

#if defined(TNX_CURVE_LEAF_X86)
#include <cstdint>
#include <immintrin.h>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("avx512f,avx2")
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx512f,avx2"))), apply_to = function)
#endif

namespace tnx_traj::curve::leaf::avx512 {

struct Ops {
    using D = __m512d;
    using M = __mmask8;
    static constexpr int W = 8;
    static D set1(double v) { return _mm512_set1_pd(v); }
    static D zero() { return _mm512_setzero_pd(); }
    static D iota() { return _mm512_set_pd(7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0); }
    static D load(const double* p) { return _mm512_loadu_pd(p); }
    static void store(double* p, D v) { _mm512_storeu_pd(p, v); }
    static D add(D a, D b) { return _mm512_add_pd(a, b); }
    static D sub(D a, D b) { return _mm512_sub_pd(a, b); }
    static D mul(D a, D b) { return _mm512_mul_pd(a, b); }
    static D div(D a, D b) { return _mm512_div_pd(a, b); }
    static M gt(D a, D b) { return _mm512_cmp_pd_mask(a, b, _CMP_GT_OQ); }
    static M lt(D a, D b) { return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ); }
    static M eq(D a, D b) { return _mm512_cmp_pd_mask(a, b, _CMP_EQ_OQ); }
    static M or_(M a, M b) { return static_cast<M>(a | b); }
    static M and_(M a, M b) { return static_cast<M>(a & b); }
    static M all_true() { return static_cast<M>(0xff); }
    static M not_(M a) { return static_cast<M>(~a); }
    static bool any(M m) { return m != 0; }
    static bool all(M m) { return m == 0xff; }
    static D blend(D a, D b, M m) { return _mm512_mask_blend_pd(m, a, b); }   // m ? b : a
};

}  // namespace tnx_traj::curve::leaf::avx512

#include "curve_leaf_impl.h"

namespace tnx_traj::curve::leaf {
const Kernels kAvx512 = {&vector_form::evaluate<avx512::Ops>, "avx512"};
}  // namespace tnx_traj::curve::leaf

#if defined(__clang__)
#pragma clang attribute pop
#endif
#endif  // TNX_CURVE_LEAF_X86
