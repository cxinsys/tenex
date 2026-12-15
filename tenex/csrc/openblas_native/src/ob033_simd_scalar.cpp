// Scalar instantiation of the element kernels (reference path).
// Ported from OpenBLAS 0.3.33 (BSD-3-Clause, The OpenBLAS Project); see
// THIRD_PARTY_NOTICES.
#define OB033_ISA_NS isa_scalar
#define OB033_ISA_SCALAR 1
#include "ob033_simd_impl.h"

namespace tnx_ob033 {
namespace detail {
const KernelTable kScalarKernels = {&isa_scalar::chain, &isa_scalar::gemv_n_4x4,
                                    &isa_scalar::gemv_t_4x4,
    &isa_scalar::trsm_solve_lt, &isa_scalar::trsm_solve_ln, &isa_scalar::axpy};
}  // namespace detail
}  // namespace tnx_ob033
