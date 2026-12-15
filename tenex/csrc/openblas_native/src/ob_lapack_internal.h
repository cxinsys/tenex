// Internal declarations of the DGESDD call tree of OpenBLAS 0.3.34 (LAPACK
// 3.12.0 Fortran of lapack-netlib, with the 3.12.1 DLARF1F / recursive DLARFT
// that 0.3.34 ships, compiled by gfortran without FMA contraction) and of the
// extra OpenBLAS kernels it reaches. The Fortran routines are ported
// statement by statement (left-to-right evaluation, every operation rounded
// separately); every BLAS call goes through the reproduced OpenBLAS
// interfaces. Arguments follow the Fortran routines: scalars by value,
// arrays by pointer to their first element, column-major, one-based indices
// in the comments.
//
// Ported from LAPACK 3.12.0 / 3.12.1 (modified BSD, Univ. of Tennessee, Univ.
// of California Berkeley, Univ. of Colorado Denver, NAG Ltd.) as shipped in
// OpenBLAS 0.3.34 lapack-netlib, and OpenBLAS 0.3.34 (BSD-3-Clause). See
// THIRD_PARTY_NOTICES.
#pragma once

#include "ob033_internal.h"

namespace tnx_ob033 {
namespace detail {

// ---- extra OpenBLAS kernels / interfaces (ob_blas_extra.cpp) ---------------
double dnrm2_k(blaslong n, const double* x, blaslong incx);
double dnrm2_f(blasint n, const double* x, blasint incx);
void dger_f(blasint m, blasint n, double alpha, const double* x, blasint incx, const double* y,
            blasint incy, double* a, blasint lda);
void drot_k(blaslong n, double* x, blaslong incx, double* y, blaslong incy, double c, double s);
void drot_f(blasint n, double* x, blasint incx, double* y, blasint incy, double c, double s);
void dswap_f(blasint n, double* x, blasint incx, double* y, blasint incy);
// DTRMM for a single GEMM block (see ob_blas_extra.cpp); aborts otherwise.
void dtrmm_f(char side, char uplo, char transa, char diag, blasint m, blasint n, double alpha,
             const double* a, blasint lda, double* b, blasint ldb);
// DTRMV 'U','N','N' (driver/level2/trmv_U.c).
void dtrmv_f(char uplo, char trans, char diag, blasint n, const double* a, blasint lda, double* x,
             blasint incx);

}  // namespace detail

// ---- LAPACK (Fortran semantics, value scalars) ------------------------------
namespace lapack {
using detail::blasint;
using detail::blaslong;

// BLAS through the reproduced OpenBLAS Fortran interfaces.
void dgemm(char ta, char tb, blasint m, blasint n, blasint k, double alpha, const double* a,
           blasint lda, const double* b, blasint ldb, double beta, double* c, blasint ldc);
void dgemv(char trans, blasint m, blasint n, double alpha, const double* a, blasint lda,
           const double* x, blasint incx, double beta, double* y, blasint incy);

double dlamch(char cmach);
double dlapy2(double x, double y);
bool disnan(double x);
double droundup_lwork(blasint lwork);
blasint iladlc(blasint m, blasint n, const double* a, blasint lda);
blasint iladlr(blasint m, blasint n, const double* a, blasint lda);

void dlacpy(char uplo, blasint m, blasint n, const double* a, blasint lda, double* b, blasint ldb);
void dlaset(char uplo, blasint m, blasint n, double alpha, double beta, double* a, blasint lda);
void dlascl(char type, blasint kl, blasint ku, double cfrom, double cto, blasint m, blasint n,
            double* a, blasint lda, blasint* info);
double dlange_m(blasint m, blasint n, const double* a, blasint lda);  // DLANGE('M')
double dlanst_m(blasint n, const double* d, const double* e);         // DLANST('M')

void dlarfg(blasint n, double* alpha, double* x, blasint incx, double* tau);
void dlarf1f(char side, blasint m, blasint n, const double* v, blasint incv, double tau,
             double* c, blasint ldc, double* work);
void dlarft(char direct, char storev, blasint n, blasint k, const double* v, blasint ldv,
            const double* tau, double* t, blasint ldt);
void dlarfb(char side, char trans, char direct, char storev, blasint m, blasint n, blasint k,
            const double* v, blasint ldv, const double* t, blasint ldt, double* c, blasint ldc,
            double* work, blasint ldwork);

void dgeqr2(blasint m, blasint n, double* a, blasint lda, double* tau, double* work,
            blasint* info);
void dgelq2(blasint m, blasint n, double* a, blasint lda, double* tau, double* work,
            blasint* info);
void dgeqrf(blasint m, blasint n, double* a, blasint lda, double* tau, double* work,
            blasint lwork, blasint* info);
void dgelqf(blasint m, blasint n, double* a, blasint lda, double* tau, double* work,
            blasint lwork, blasint* info);
void dorg2r(blasint m, blasint n, blasint k, double* a, blasint lda, const double* tau,
            double* work, blasint* info);
void dorgl2(blasint m, blasint n, blasint k, double* a, blasint lda, const double* tau,
            double* work, blasint* info);
void dorgqr(blasint m, blasint n, blasint k, double* a, blasint lda, const double* tau,
            double* work, blasint lwork, blasint* info);
void dorglq(blasint m, blasint n, blasint k, double* a, blasint lda, const double* tau,
            double* work, blasint lwork, blasint* info);
void dgebd2(blasint m, blasint n, double* a, blasint lda, double* d, double* e, double* tauq,
            double* taup, double* work, blasint* info);
void dgebrd(blasint m, blasint n, double* a, blasint lda, double* d, double* e, double* tauq,
            double* taup, double* work, blasint lwork, blasint* info);
void dorm2r(char side, char trans, blasint m, blasint n, blasint k, const double* a, blasint lda,
            const double* tau, double* c, blasint ldc, double* work, blasint* info);
void dorml2(char side, char trans, blasint m, blasint n, blasint k, const double* a, blasint lda,
            const double* tau, double* c, blasint ldc, double* work, blasint* info);
void dormqr(char side, char trans, blasint m, blasint n, blasint k, const double* a, blasint lda,
            const double* tau, double* c, blasint ldc, double* work, blasint lwork,
            blasint* info);
void dormlq(char side, char trans, blasint m, blasint n, blasint k, const double* a, blasint lda,
            const double* tau, double* c, blasint ldc, double* work, blasint lwork,
            blasint* info);
void dormbr(char vect, char side, char trans, blasint m, blasint n, blasint k, const double* a,
            blasint lda, const double* tau, double* c, blasint ldc, double* work, blasint lwork,
            blasint* info);

// Bidiagonal SVD (ob_lapack_bdsdc.cpp).
void dlartg(double f, double g, double* c, double* s, double* r);
void dlas2(double f, double g, double h, double* ssmin, double* ssmax);
void dlasv2(double f, double g, double h, double* ssmin, double* ssmax, double* snr,
            double* csr, double* snl, double* csl);
void dlasr(char side, char pivot, char direct, blasint m, blasint n, const double* c,
           const double* s, double* a, blasint lda);
void dlamrg(blasint n1, blasint n2, const double* a, blasint dtrd1, blasint dtrd2,
            blasint* index);
void dlasdt(blasint n, blasint* lvl, blasint* nd, blasint* inode, blasint* ndiml,
            blasint* ndimr, blasint msub);
void dlaed6(blasint kniter, bool orgati, double rho, const double* d, const double* z,
            double finit, double* tau, blasint* info);
void dlasd5(blasint i, const double* d, const double* z, double* delta, double rho,
            double* dsigma, double* work);
void dlasd4(blasint n, blasint i, const double* d, const double* z, double* delta, double rho,
            double* sigma, double* work, blasint* info);
void dlasd2(blasint nl, blasint nr, blasint sqre, blasint* k, double* d, double* z,
            double alpha, double beta, double* u, blasint ldu, double* vt, blasint ldvt,
            double* dsigma, double* u2, blasint ldu2, double* vt2, blasint ldvt2,
            blasint* idxp, blasint* idx, blasint* idxc, blasint* idxq, blasint* coltyp,
            blasint* info);
void dlasd3(blasint nl, blasint nr, blasint sqre, blasint k, double* d, double* q,
            blasint ldq, double* dsigma, double* u, blasint ldu, double* u2, blasint ldu2,
            double* vt, blasint ldvt, double* vt2, blasint ldvt2, blasint* idxc,
            blasint* ctot, double* z, blasint* info);
void dlasd1(blasint nl, blasint nr, blasint sqre, double* d, double* alpha, double* beta,
            double* u, blasint ldu, double* vt, blasint ldvt, blasint* idxq, blasint* iwork,
            double* work, blasint* info);
void dlasd0(blasint n, blasint sqre, double* d, double* e, double* u, blasint ldu, double* vt,
            blasint ldvt, blasint smlsiz, blasint* iwork, double* work, blasint* info);
void dbdsqr(char uplo, blasint n, blasint ncvt, blasint nru, blasint ncc, double* d,
            double* e, double* vt, blasint ldvt, double* u, blasint ldu, double* c,
            blasint ldc, double* work, blasint* info);
void dlasdq(char uplo, blasint sqre, blasint n, blasint ncvt, blasint nru, blasint ncc,
            double* d, double* e, double* vt, blasint ldvt, double* u, blasint ldu, double* c,
            blasint ldc, double* work, blasint* info);
// DBDSDC for COMPQ = 'I'.
void dbdsdc(char uplo, char compq, blasint n, double* d, double* e, double* u, blasint ldu,
            double* vt, blasint ldvt, double* q, blasint* iq, double* work, blasint* iwork,
            blasint* info);

// DGESDD with JOBZ = 'S' (argument checks for every JOBZ; the workspace query
// and the computation are reproduced for 'S', the job Slingshot uses, for every
// shape; another JOBZ aborts).
void dgesdd(char jobz, blasint m, blasint n, double* a, blasint lda, double* s, double* u,
            blasint ldu, double* vt, blasint ldvt, double* work, blasint lwork, blasint* iwork,
            blasint* info);

}  // namespace lapack
}  // namespace tnx_ob033
