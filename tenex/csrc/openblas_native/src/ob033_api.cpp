// Fortran-ABI entry points (BlasLapack signatures) for DGEMV, DGESV, DLANGE
// and DGECON; DGEMM is in ob033_level3.cpp. Argument handling follows
// OpenBLAS 0.3.33 interface/gemv.c and interface/lapack/gesv.c and LAPACK
// 3.12.0 dlange.f / dgecon.f. Compile with -ffp-contract=off.
//
// Ported from OpenBLAS 0.3.33 (BSD-3-Clause, The OpenBLAS Project; GotoBLAS
// files BSD, The University of Texas at Austin) and LAPACK 3.12.0 (modified
// BSD). See THIRD_PARTY_NOTICES.
#include <algorithm>
#include <cctype>

#include "ob033_internal.h"
#include "../include/openblas033_native.h"

namespace tnx_ob033 {
namespace detail {

void dgemv_entry(const char* trans_p, const int* m_p, const int* n_p, const double* alpha_p,
           const double* a, const int* lda_p, const double* x, const int* incx_p,
           const double* beta_p, double* y, const int* incy_p, std::size_t) {
    char trans = static_cast<char>(std::toupper(static_cast<unsigned char>(*trans_p)));
    const blasint m = *m_p, n = *n_p, lda = *lda_p, incx = *incx_p, incy = *incy_p;
    const double alpha = *alpha_p, beta = *beta_p;
    blasint info = 0;
    int i = -1;
    if (trans == 'N') i = 0;
    if (trans == 'T') i = 1;
    if (trans == 'R') i = 0;
    if (trans == 'C') i = 1;
    if (incy == 0) info = 11;
    if (incx == 0) info = 8;
    if (lda < std::max(1, m)) info = 6;
    if (n < 0) info = 3;
    if (m < 0) info = 2;
    if (i < 0) info = 1;
    if (info != 0) {
        xerbla("DGEMV ", info);
        return;
    }
    if (m == 0 || n == 0) return;
    const blasint lenx = i ? m : n;
    const blasint leny = i ? n : m;
    if (beta != 1.0) dscal_k(leny, beta, y, incy < 0 ? -incy : incy, 0);
    if (alpha == 0.0) return;
    if (incx < 0) x -= static_cast<blaslong>(lenx - 1) * incx;
    if (incy < 0) y -= static_cast<blaslong>(leny - 1) * incy;
    if (i == 0)
        dgemv_n_k(m, n, alpha, a, lda, x, incx, y, incy);
    else
        dgemv_t_k(m, n, alpha, a, lda, x, incx, y, incy);
}

void dgesv_entry(const int* n_p, const int* nrhs_p, double* a, const int* lda_p, int* ipiv, double* b,
           const int* ldb_p, int* info_p) {
    const blasint n = *n_p, nrhs = *nrhs_p, lda = *lda_p, ldb = *ldb_p;
    blasint info = 0;
    if (ldb < std::max(1, n)) info = 7;
    if (lda < std::max(1, n)) info = 4;
    if (nrhs < 0) info = 2;
    if (n < 0) info = 1;
    if (info) {
        xerbla("DGESV", info);
        *info_p = -info;
        return;
    }
    *info_p = 0;
    if (n == 0) return;
    *info_p = dgesv_native(n, nrhs, a, lda, ipiv, b, ldb);
}

double dlange_entry(const char* norm, const int* m, const int* n, const double* a, const int* lda,
              double* work, std::size_t) {
    return dlange_native(*norm, *m, *n, a, *lda, work);
}

void dgecon_entry(const char* norm, const int* n, const double* a, const int* lda, const double* anorm,
            double* rcond, double* work, int* iwork, int* info, std::size_t) {
    dgecon_native(*norm, *n, a, *lda, *anorm, rcond, work, iwork, info);
}

}  // namespace detail
}  // namespace tnx_ob033
