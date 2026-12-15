// BLAS/LAPACK provider of the exact Monocle 3 path (TENEX code).
//
// The native Monocle 3 modules (tenex/csrc/trajectory/) call BLAS and LAPACK only
// through tnx_traj::ppt::BlasLapack (dgemm, dgemv, dgesv, dlange, dgecon; Fortran
// ABI, LP64). Their results equal those of OpenBLAS 0.3.33 at one thread on the
// Cooperlake/SkylakeX dispatch, so the provider must compute exactly what those routines
// compute. It is the native reproduction in tenex/csrc/openblas_native/, linked into
// the extension; no BLAS library is loaded at run time.
#pragma once

#include "trajectory/principal_graph/matrix_ops.h"

namespace tnx_pt {

// The provider: the five tnx_ob033 functions of tenex/csrc/openblas_native/, and the
// optional pieces of that reproduction (dgemm_nn_part and its helpers, dgesv_threads)
// with which SimplePPT forms its products in row tiles and solves on several threads.
const tnx_traj::ppt::BlasLapack& monocle3_blas_provider();

// The instruction set the native kernels use ("avx512", "avx2" or "scalar"; results are
// identical for every choice, only the speed differs). The test hook ob033_isa overrides it.
const char* monocle3_blas_isa();

}  // namespace tnx_pt
