# OpenBLAS (including files inherited from GotoBLAS)

Upstream: https://github.com/OpenMathLib/OpenBLAS, 0.3.34 (orders checked against the pinned NumPy and SciPy OpenBLAS builds); for `tenex/csrc/openblas_native`: 0.3.33 and 0.3.34 (Cooperlake/SkylakeX kernels, orders checked against `libopenblasp-r0.3.33.so` and `libopenblasp-r0.3.34.so`). The `LICENSE` and `GotoBLAS_00License.txt` files of 0.3.33 are byte identical to the copies below.

License: BSD-3-Clause (The OpenBLAS Project); the x86-64 NRM2 kernels, DGER and other GotoBLAS files: BSD (The University of Texas at Austin).

Files in this directory:

- `LICENSE`: verbatim copy of `openblas-0.3.34/LICENSE` from the upstream source (SHA256 `190b5a9c8d9723fe958ad33916bd7346d96fab3c5ea90832bb02d854f620fcff`)
- `GOTOBLAS_LICENSE`: verbatim copy of `openblas-0.3.34/GotoBLAS_00License.txt` from the upstream source (SHA256 `38d9eb2e3d49d73fa12b18729a112fa949f7887c3ff12be23a02c0c97d9fb5b8`)
- `README.md`: this file

TENEX files that port code from, or reproduce the numerical behavior of, this project:

- `tenex/csrc/pseudotime_common.h`: ddot_self (DDOT accumulation order)
- `tenex/csrc/pseudotime_numpy.h`: openblas_dot_tail, openblas_dot_compute, openblas_quickdivide, openblas_ddot
- `tenex/csrc/dpt_arnaud/openblas_order.h, f80.h, dense/restart.h`: DNRM2 (x87), DGEMV, DGER, DAXPY, DROT orders
- `tenex/csrc/openblas_native/include/openblas033_native.h, openblas034_native.h, src/ob033_internal.h, ob033_level1.cpp, ob033_level2.cpp, ob033_level3.cpp, ob033_lapack.cpp, ob033_api.cpp, ob033_simd_impl.h, ob033_simd_scalar.cpp, ob033_simd_avx2.cpp, ob033_simd_avx512.cpp, ob_variants.cpp`: DGEMM (small-matrix kernels, level-3 driver, dgemm_kernel_16x2_skylakex), DGEMV (dgemv_n_4, dgemv_t_4), DGESV (getrf_single, getf2_k, getrs_single, trsm_L, generic trsm kernels, LASWP), DTRSV, DASUM, DDOT, DAXPY, DSCAL, IDAMAX (iamax_sse2.S) orders; the GEMM and GETRF blocking and the DGEMV tails of 0.3.33 and of 0.3.34 (BLAS/LAPACK of the exact Monocle 3 path and of the Slingshot reference covariance solve and single-cluster PC1)
- `tenex/csrc/openblas_native/src/ob_blas_extra.cpp`: DNRM2 (nrm2.S), DGER, DROT, DSWAP, DTRMM (trmm_L and trmm_R drivers, TRMM kernels), DTRMV orders (reached by DGESDD)

No code of this project is linked or called at run time. The license applies to the derived portions only and does not change the license of TENEX. All third-party notices are collected in `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).
