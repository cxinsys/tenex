// Native reproduction of the OpenBLAS 0.3.34 DYNAMIC_ARCH library that the
// Slingshot reference uses (libopenblasp-r0.3.34.so, conda-forge
// build, GCC 15.3.0, core "Cooperlake" = SKYLAKEX kernels, one thread, LAPACK
// 3.12.0 in lapack-netlib), so that the TENEX Slingshot path runs without
// loading a BLAS or LAPACK library at run time.
//
// ABI note. Same Fortran signatures as tnx_ob033 (LP64, scalars by pointer,
// hidden string lengths last). The kernels are shared with tnx_ob033 (the
// OpenBLAS kernel sources of 0.3.33 and 0.3.34 are identical for every routine
// reproduced here); this variant differs in the Cooperlake gotoblas
// parameters of the 0.3.34 library (dgemm_p = 512, dgemm_q = 512,
// dgemm_r = 32240 instead of 192 / 384 / 43472, from the L2/L3-dependent
// Cooperlake block of its param.h), which change the GEMM, GETRF and TRSM
// blocking. See openblas033_native.h for the description of each routine and
// THIRD_PARTY_NOTICES (OpenBLAS and LAPACK entries) for the file list and
// license texts.
//
// Ported from OpenBLAS 0.3.34 (BSD-3-Clause, The OpenBLAS Project; GotoBLAS
// files BSD, The University of Texas at Austin) and LAPACK 3.12.0 as shipped in
// OpenBLAS 0.3.34 lapack-netlib (modified BSD).
#pragma once

#include <cstddef>

namespace tnx_ob034 {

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

// DGESDD of the 0.3.34 library (LAPACK 3.12.0 Fortran with the OpenBLAS
// kernels below it), JOBZ = 'S' only, every shape: the unblocked QR/LQ/
// bidiagonalisation up to min(M, N) = 128 and the blocked DGEQRF, DGELQF,
// DORGQR, DORGLQ and DGEBRD (DLABRD) above it, with the DTRMM of DLARFB in one or
// more blocks of GEMM_P rows. Argument errors are reported as by the library
// (XERBLA message, INFO < 0); another JOBZ throws std::runtime_error instead of
// returning results that were not verified, so callers check dgesdd_supported()
// first. Workspace query (LWORK = -1) and INFO are reproduced bit for bit.
void dgesdd(const char* jobz, const int* m, const int* n, double* a, const int* lda, double* s,
            double* u, const int* ldu, double* vt, const int* ldvt, double* work,
            const int* lwork, int* iwork, int* info, std::size_t jobz_len);
// True when dgesdd reproduces this call (JOBZ = 'S' or 's').
bool dgesdd_supported(char jobz, int m, int n);

}  // namespace tnx_ob034
