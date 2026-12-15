// AVX2 forms of the soft-pass loops of the tiled CPU engine (tiled_soft_kernels.h,
// tiled_soft_kernels_impl.h). The target is selected by pragma, so the file compiles with the
// common flags (-ffp-contract=off: no fused multiply-add); it runs only when the CPU has the
// instruction set. System and project headers come first, so that only this file's kernels
// get the target attribute. On other hosts, and with TNX_DISABLE_X86_SIMD, the file is empty.
#include "tiled_soft_kernels.h"

#if defined(TNX_TILED_SOFT_X86)
#include <cstdint>
#include <immintrin.h>

#include "tiled_principal_graph_core.h"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("avx2")
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#endif

namespace tnx_pt::tiled_graph::soft_kernels::avx2 {

struct Ops {
    using D = __m256d;
    using M = __m256d;
    using I = __m256i;
    static constexpr int W = 4;
    static D set1(double v) { return _mm256_set1_pd(v); }
    static D zero() { return _mm256_setzero_pd(); }
    static D load(const double* p) { return _mm256_loadu_pd(p); }
    static void store(double* p, D v) { _mm256_storeu_pd(p, v); }
    static D add(D a, D b) { return _mm256_add_pd(a, b); }
    static D sub(D a, D b) { return _mm256_sub_pd(a, b); }
    static D mul(D a, D b) { return _mm256_mul_pd(a, b); }
    static D div(D a, D b) { return _mm256_div_pd(a, b); }
    static D neg(D a) { return _mm256_xor_pd(a, _mm256_set1_pd(-0.0)); }
    static M gt(D a, D b) { return _mm256_cmp_pd(a, b, _CMP_GT_OQ); }
    static M lt(D a, D b) { return _mm256_cmp_pd(a, b, _CMP_LT_OQ); }
    static M eq(D a, D b) { return _mm256_cmp_pd(a, b, _CMP_EQ_OQ); }
    static M neq(D a, D b) { return _mm256_cmp_pd(a, b, _CMP_NEQ_UQ); }
    static M or_(M a, M b) { return _mm256_or_pd(a, b); }
    static M and_(M a, M b) { return _mm256_and_pd(a, b); }
    static M andnot(M a, M b) { return _mm256_andnot_pd(a, b); }   // b and not a
    static M not_(M a) { return _mm256_xor_pd(a, _mm256_castsi256_pd(_mm256_set1_epi64x(-1))); }
    static bool any(M m) { return _mm256_movemask_pd(m) != 0; }
    static bool all(M m) { return _mm256_movemask_pd(m) == 0xf; }
    static bool lane(M m, int i) { return (_mm256_movemask_pd(m) >> i) & 1; }
    static D blend(D a, D b, M m) { return _mm256_blendv_pd(a, b, m); }   // m ? b : a
    static I as_int(D a) { return _mm256_castpd_si256(a); }
    static D as_double(I a) { return _mm256_castsi256_pd(a); }
    static I set1_i(int64_t v) { return _mm256_set1_epi64x(v); }
    template <int S> static I srl(I a) { return _mm256_srli_epi64(a, S); }
    template <int S> static I sll(I a) { return _mm256_slli_epi64(a, S); }
    static I and_i(I a, int64_t b) { return _mm256_and_si256(a, _mm256_set1_epi64x(b)); }
    static I add_i(I a, I b) { return _mm256_add_epi64(a, b); }
    // Comparisons of small non-negative integers (signed compare).
    static M igt(I a, int64_t b) { return _mm256_castsi256_pd(_mm256_cmpgt_epi64(a, _mm256_set1_epi64x(b))); }
    static M ilt(I a, int64_t b) { return _mm256_castsi256_pd(_mm256_cmpgt_epi64(_mm256_set1_epi64x(b), a)); }
    static I load_i(const int64_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
    static void store_i(int64_t* p, I v) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v); }
    static M ilt_v(I a, I b) { return _mm256_castsi256_pd(_mm256_cmpgt_epi64(b, a)); }
    static I blend_i(I a, I b, M m) {
        return _mm256_castpd_si256(_mm256_blendv_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b), m));
    }
    static I gather(const uint64_t* table, I index) {
        return _mm256_i64gather_epi64(reinterpret_cast<const long long*>(table), index, 8);
    }
};

}  // namespace tnx_pt::tiled_graph::soft_kernels::avx2

#include "tiled_soft_kernels_impl.h"

namespace tnx_pt::tiled_graph::soft_kernels {
const Kernels kAvx2 = {&vector_forms::normalizers<avx2::Ops>, &vector_forms::bucket_sums<avx2::Ops>,
                       &vector_forms::nearest_bucket<avx2::Ops>, "avx2"};
}  // namespace tnx_pt::tiled_graph::soft_kernels

#if defined(__clang__)
#pragma clang attribute pop
#endif
#endif  // TNX_TILED_SOFT_X86
