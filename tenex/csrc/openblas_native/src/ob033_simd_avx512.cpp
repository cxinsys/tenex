// AVX-512F instantiation of the element kernels (same arithmetic per element
// as the scalar path). The target is selected by pragma, so the file compiles
// with the common flags; it runs only when the CPU supports AVX-512F, AVX2
// and FMA. Ported from OpenBLAS 0.3.33 (BSD-3-Clause, The OpenBLAS Project);
// see THIRD_PARTY_NOTICES.
// System and project headers first, so that only this file's kernels get the
// target attribute (no inline function of a shared header is compiled for it).
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(TNX_DISABLE_X86_SIMD)
#include <cmath>
#include <immintrin.h>

#include "ob033_internal.h"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("avx512f,avx2,fma")
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx512f,avx2,fma"))), apply_to = function)
#endif
#define OB033_ISA_NS isa_avx512
#define OB033_ISA_AVX512 1
#include "ob033_simd_impl.h"

namespace tnx_ob033 {
namespace detail {
const KernelTable kAvx512Kernels = {&isa_avx512::chain, &isa_avx512::gemv_n_4x4,
                                    &isa_avx512::gemv_t_4x4,
    &isa_avx512::trsm_solve_lt, &isa_avx512::trsm_solve_ln, &isa_avx512::axpy};
}  // namespace detail
}  // namespace tnx_ob033
#if defined(__clang__)
#pragma clang attribute pop
#endif
#endif
