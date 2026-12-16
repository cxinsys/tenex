// Native reproduction of BLAS/LAPACK routines exactly as the OpenBLAS
// 0.3.33 DYNAMIC_ARCH library of the Monocle 3 reference computes them on the reference
// machine (libopenblasp-r0.3.33.so, core "Cooperlake" = SKYLAKEX kernels,
// one thread), so that the TENEX Monocle 3 exact path can run without
// loading a BLAS library at run time.
//
// ABI note. The functions below have exactly the Fortran signatures of the
// provider struct tnx_traj::ppt::BlasLapack (trajectory/principal_graph/
// matrix_ops.h): LP64 integers, scalars by pointer, hidden string lengths last.
// They reproduce, operation for operation, the code path that OpenBLAS
// 0.3.33 dispatches to on a Cooperlake/SkylakeX core with one thread:
//   * dgemm : interface/gemm.c -> SkylakeX small-matrix kernels
//             (dgemm_small_kernel_{nn,tn}_skylakex.c, permit MNK <= 1e6; TN
//             also needs M*N <= 1200 and K >= 32) or the single-thread level-3
//             driver (driver/level3/level3.c, GEMM_P = 192, GEMM_Q = 384,
//             GEMM_R = 43472, GEMM_UNROLL_M = 16, GEMM_UNROLL_N = 2, driver
//             compiled without SKYLAKEX so the first row block uses column
//             chunks of 3 * GEMM_UNROLL_N) with dgemm_kernel_16x2_skylakex.c
//             and dgemm_beta_skylakex.c. All of TRANSA, TRANSB in {N, T}
//             (and R, C, which are N, T for real data); general alpha, beta.
//   * dgemv : interface/gemv.c -> dscal (beta), dgemv_n_4.c with
//             dgemv_n_microk_skylakex-4.c, dgemv_t_4.c with
//             dgemv_t_microk_haswell-4.c (all increments).
//   * dgesv : interface/lapack/gesv.c -> getrf_single (recursive, getf2_k,
//             LASWP, generic trsm_kernel_LT, GEMM kernel) and getrs_N_single
//             (TRSV_NLU/NUN for one right-hand side, otherwise trsm_L.c with
//             generic trsm_kernel_LT/LN and the GEMM kernel).
//   * dlange: reference LAPACK 3.12 dlange.f (norms '1'/'O', 'I', 'M',
//             'F'/'E' with dlassq.f90), as compiled into the library
//             (gfortran, no FMA contraction).
//   * dgecon: reference LAPACK 3.12 dgecon.f with dlacn2.f, dlatrs.f and
//             drscl.f (OpenBLAS copy, DLABAD no-op), whose inner BLAS calls
//             (DTRSV NLU/NUN/TUN/TLU via driver/level2/trsv_{L,U}.c with
//             DTB_ENTRIES = 64, IDAMAX iamax_sse2.S, DASUM dasum.c +
//             SkylakeX micro-kernel, DDOT, DAXPY, DSCAL) follow the
//             SkylakeX kernels.
// Every fused multiply-add of the library is an explicit std::fma (or a
// vfmadd intrinsic in the SIMD translation units); everything else is a
// separately rounded binary64 operation. The library sources are compiled
// with -ffp-contract=off. The SIMD translation units (AVX-512 or AVX2+FMA,
// selected at run time) compute the same IEEE operations per element as the
// scalar reference path; only the speed differs.
//
// Address dependence. DASUM's SkylakeX kernel peels elements until the
// vector is 64-byte aligned when n >= 256, so DASUM (and hence DGECON's
// estimate) depends on the address of its argument modulo 64, exactly as in
// the library. The native functions use the caller's arrays in the same way,
// so the result equals the library's result on the same buffers.
//
// Not reproduced: the multi-threaded OpenBLAS paths, and xerbla beyond
// printing OpenBLAS's message (the caller reports such errors itself). The
// x86 NaN payload/sign of results is reproduced for NaNs the routines
// generate themselves (default NaN, sign preserved through vfnmadd); inputs
// that already contain NaNs of different payloads may propagate a different
// one of them where several meet in one operation.
//
// Ported from OpenBLAS 0.3.33 (BSD-3-Clause, The OpenBLAS Project; GotoBLAS
// files BSD, The University of Texas at Austin) and reference LAPACK 3.12.0
// as shipped in OpenBLAS 0.3.33 lapack-netlib (modified BSD, Univ. of
// Tennessee, Univ. of California Berkeley, Univ. of Colorado Denver). See
// THIRD_PARTY_NOTICES (OpenBLAS and LAPACK entries) for the file list and
// license texts.
#pragma once

#include <cstddef>
#include <cstdint>

namespace tnx_ob033 {

// ---- the five provider functions (BlasLapack signatures) -------------------
void dgemm(const char* transa, const char* transb, const int* m, const int* n, const int* k,
           const double* alpha, const double* a, const int* lda, const double* b, const int* ldb,
           const double* beta, double* c, const int* ldc, std::size_t transa_len,
           std::size_t transb_len);
void dgemv(const char* trans, const int* m, const int* n, const double* alpha, const double* a,
           const int* lda, const double* x, const int* incx, const double* beta, double* y,
           const int* incy, std::size_t trans_len);
void dgesv(const int* n, const int* nrhs, double* a, const int* lda, int* ipiv, double* b,
           const int* ldb, int* info);
double dlange(const char* norm, const int* m, const int* n, const double* a, const int* lda,
              double* work, std::size_t norm_len);
void dgecon(const char* norm, const int* n, const double* a, const int* lda, const double* anorm,
            double* rcond, double* work, int* iwork, int* info, std::size_t norm_len);

// ---- pieces of a level-3 product (TENEX extension) ----------------------------
// For C = alpha A B formed by dgemm("N", "N", m, n, k, alpha, A, lda, B, ldb,
// 0, C, ldc) on the level-3 driver (dgemm_nn_takes_driver; the small-matrix
// kernels are not split), dgemm_nn_part computes the elements of rows
// [row_begin, row_end) and columns [col_begin, col_end) of C with exactly the
// operations that call gives them, restricted to the K panels of the driver
// in [k_begin, k_end): with k_begin = 0 the elements are set to +0 first (the
// beta = 0 step), otherwise the panels are added to the values in C. k_begin
// and k_end must be panel boundaries: dgemm_k_panel_floor(k, l) is the
// largest panel start <= l (k itself ends the last panel). a, b and c point at
// A(row_begin, k_begin), B(k_begin, col_begin) and C(row_begin, col_begin).
// Pieces over disjoint elements are independent (several threads may compute
// them), and calls for consecutive panel ranges in increasing order give the
// bits of the full call. Returns false, without writing, for a request
// outside these rules.
bool dgemm_nn_takes_driver(std::int64_t m, std::int64_t n, std::int64_t k);
std::int64_t dgemm_k_panel_floor(std::int64_t k, std::int64_t l);
bool dgemm_nn_part(std::int64_t m, std::int64_t n, std::int64_t k, double alpha, const double* a,
                   std::int64_t lda, const double* b, std::int64_t ldb, double* c, std::int64_t ldc,
                   std::int64_t row_begin, std::int64_t row_end, std::int64_t col_begin,
                   std::int64_t col_end, std::int64_t k_begin, std::int64_t k_end);
// The element form of most rows of that product: the elements of rows [0, r)
// of C (r = dgemm_nn_chain_rows(m, n, k), at least m - 7) are formed, in each
// K panel [k0, k1) in increasing order, as one FMA chain acc = fma(A(i, l),
// B(l, j), acc) over l = k0, ..., k1 - 1 from acc = +0 and added as
// C(i, j) = fma(acc, alpha, C(i, j)), C(i, j) = +0 before the first panel. The
// rows after r (a tail of the last row block) may keep partial sums. Returns 0
// when the product does not take the driver.
std::int64_t dgemm_nn_chain_rows(std::int64_t m, std::int64_t n, std::int64_t k);

// dgesv with up to `threads` worker threads for its independent loops (the
// trailing updates and TRSM columns of GETRF, the right-hand-side columns of
// GETRS); the result equals that of dgesv for every thread count.
void dgesv_threads(const int* n, const int* nrhs, double* a, const int* lda, int* ipiv, double* b,
                   const int* ldb, int* info, std::int64_t threads);

// dgesv without the products that have an exactly zero factor: for systems whose LU
// factors keep few non-zeros (a tree Laplacian plus a diagonal), the work falls from
// O(n^3) to about O(n nnz(L + U)), and every output equals that of dgesv bit for bit
// (each element gets dgesv's operations over its non-zero terms, in their order and
// partial sums; a zero term can change only the sign of a zero). Returns true with a,
// ipiv, b and *info as dgesv gives them; false when its work passes `limit` (in units of
// visited matrix entries and terms), a value is not finite, or an argument is invalid.
// After false, a and b may be partly overwritten (call dgesv on fresh copies). The solves
// run on up to `threads` workers (the same result).
bool dgesv_zero_skipping(const int* n, const int* nrhs, double* a, const int* lda, int* ipiv, double* b,
                         const int* ldb, int* info, std::int64_t limit, std::int64_t threads);

// ---- the DGESDD and level-1 routines of the 0.3.33 library ---------------------
// DGESDD of the 0.3.33 library (LAPACK 3.12.0 Fortran of its lapack-netlib copy over
// the 0.3.33 kernels), JOBZ = 'S' only, as tnx_ob034::dgesdd for 0.3.34. The LAPACK
// copies of the two releases differ in the recursive DLARFT (0.3.33 recurses down to
// one reflector), the T workspace of DORMQR and DORMLQ (a fixed 65 x 64 block in
// 0.3.33), the deflation tolerance of DLASD2 (8 EPS instead of 64 EPS) and the sign
// of a zero singular value after DBDSQR (0.3.33 keeps a negative zero), and the GCC 14
// build of 0.3.33 forms every DROT element as x' = fma(c, x, s*y), y' = fma(c, y,
// -(s*x)). Another JOBZ throws std::runtime_error (check dgesdd_supported()).
void dgesdd(const char* jobz, const int* m, const int* n, double* a, const int* lda, double* s,
            double* u, const int* ldu, double* vt, const int* ldvt, double* work,
            const int* lwork, int* iwork, int* info, std::size_t jobz_len);
bool dgesdd_supported(char jobz, int m, int n);
// DNRM2 (x87: four extended-precision partial sums, the root in extended precision,
// one rounding to double), DDOT, DAXPY (y = fma(alpha, x, y)) and DSCAL (x = x * alpha)
// as the 0.3.33 library computes them at one thread (Fortran interfaces).
double dnrm2(const int* n, const double* x, const int* incx);
double ddot(const int* n, const double* x, const int* incx, const double* y, const int* incy);
void daxpy(const int* n, const double* alpha, const double* x, const int* incx, double* y, const int* incy);
void dscal(const int* n, const double* alpha, double* x, const int* incx);

// ---- kernel selection (results are identical for every choice) -------------
enum class Isa { scalar = 0, avx2 = 1, avx512 = 2 };
// The ISA used by the SIMD translation units. Defaults to the best one the
// CPU supports; the test hook ob033_isa = scalar, avx2 or avx512
// overrides it at first use (an unknown value or an instruction set that the
// CPU does not support is an error, with no substitution).
Isa current_isa();
// Force an ISA (tests). Returns false if the CPU does not support it.
bool set_isa(Isa isa);
const char* isa_name(Isa isa);

}  // namespace tnx_ob033
