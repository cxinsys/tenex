// Householder part of the DGESDD call tree (LAPACK 3.12.0 + the 3.12.1
// DLARF1F / DLARFT_LVL2 that OpenBLAS 0.3.34 lapack-netlib ships; under the
// 0.3.33 variant the recursive DLARFT and the fixed T workspace of DORMQR and
// DORMLQ of the LAPACK copy of OpenBLAS 0.3.33): DLARFG,
// DLARF1F, DLARFT (recursive driver and DLARFT_LVL2), DLARFB, DGEQR2,
// DGELQ2, DGEQRF, DGELQF, DORG2R, DORGL2, DORGQR, DORGLQ, DGEBD2, DLABRD,
// DGEBRD, DORM2R, DORML2, DORMQR, DORMLQ, DORMBR, with the blocked paths of
// DGEQRF, DGELQF, DORGQR, DORGLQ and DGEBRD (min(m, n) > 128). Statement-by-
// statement ports (gfortran evaluates left to right without FMA contraction);
// BLAS calls go through the reproduced OpenBLAS interfaces. Compile with
// -ffp-contract=off.
//
// Paths that DGESDD with JOBZ = 'S' does not reach (DLARFT and DLARFB with
// DIRECT = 'B', the recursive DLARFT for K >= 64) throw std::runtime_error
// instead of computing something that is not verified.
//
// Ported from LAPACK (modified BSD; Univ. of Tennessee, Univ. of California
// Berkeley, Univ. of Colorado Denver, NAG Ltd.). See THIRD_PARTY_NOTICES.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "ob_lapack_internal.h"

namespace tnx_ob033 {
namespace lapack {

namespace {
inline char up(char c) { return (c >= 'a' && c <= 'z') ? static_cast<char>(c - 32) : c; }
inline bool lsame(char a, char b) { return up(a) == up(b); }
[[noreturn]] void not_reproduced(const char* what) {
    throw std::runtime_error(std::string("DGESDD: ") + what + " is outside the supported domain");
}
// Fortran SIGN(a, b) for doubles: |a| with the sign bit of b.
inline double fsign(double a, double b) { return std::copysign(std::fabs(a), b); }
// ILAENV values used by this tree (ilaenv.f of lapack-netlib).
constexpr blasint kNb = 32;   // ISPEC 1: GEQRF/GELQF/GEBRD/ORGQR/ORGLQ/ORMQR/ORMLQ
constexpr blasint kNx = 128;  // ISPEC 3: GEQRF/GELQF/GEBRD/ORGQR/ORGLQ
constexpr blasint kNbMin = 2; // ISPEC 2
constexpr blasint kNxLarft = 64;  // ISPEC 3: DLARFT
}  // namespace

// Element access with Fortran (one-based, column-major) indices.
#define AE(arr, ld, i, j) (arr)[((i)-1) + static_cast<blaslong>((j)-1) * (ld)]

// ------------------------------------------------------------------ DLARFG
void dlarfg(blasint n, double* alpha, double* x, blasint incx, double* tau) {
    if (n <= 1) {
        *tau = 0.0;
        return;
    }
    double xnorm = detail::dnrm2_f(n - 1, x, incx);
    if (xnorm == 0.0) {
        *tau = 0.0;
    } else {
        double beta = -fsign(dlapy2(*alpha, xnorm), *alpha);
        const double safmin = dlamch('S') / dlamch('E');
        blasint knt = 0;
        if (std::fabs(beta) < safmin) {
            const double rsafmn = 1.0 / safmin;
            do {
                ++knt;
                detail::dscal_f(n - 1, rsafmn, x, incx);
                beta = beta * rsafmn;
                *alpha = *alpha * rsafmn;
            } while (std::fabs(beta) < safmin && knt < 20);
            xnorm = detail::dnrm2_f(n - 1, x, incx);
            beta = -fsign(dlapy2(*alpha, xnorm), *alpha);
        }
        *tau = (beta - *alpha) / beta;
        detail::dscal_f(n - 1, 1.0 / (*alpha - beta), x, incx);
        for (blasint j = 1; j <= knt; ++j) beta = beta * safmin;
        *alpha = beta;
    }
}

// ----------------------------------------------------------------- DLARF1F
void dlarf1f(char side, blasint m, blasint n, const double* v, blasint incv, double tau,
             double* c, blasint ldc, double* work) {
    const bool applyleft = lsame(side, 'L');
    blasint lastv = 1;
    blasint lastc = 0;
    if (tau != 0.0) {
        lastv = applyleft ? m : n;
        blasint i = (incv > 0) ? 1 + (lastv - 1) * incv : 1;
        while (lastv > 1 && v[i - 1] == 0.0) {
            --lastv;
            i -= incv;
        }
        if (applyleft)
            lastc = iladlc(lastv, n, c, ldc);
        else
            lastc = iladlr(m, lastv, c, ldc);
    }
    if (lastc == 0) return;
    if (applyleft) {
        if (lastv == 1) {
            detail::dscal_f(lastc, 1.0 - tau, c, ldc);
        } else {
            dgemv('T', lastv - 1, lastc, 1.0, c + 1, ldc, v + incv, incv, 0.0, work, 1);
            detail::daxpy_f(lastc, 1.0, c, ldc, work, 1);
            detail::daxpy_f(lastc, -tau, work, 1, c, ldc);
            detail::dger_f(lastv - 1, lastc, -tau, v + incv, incv, work, 1, c + 1, ldc);
        }
    } else {
        if (lastv == 1) {
            detail::dscal_f(lastc, 1.0 - tau, c, 1);
        } else {
            dgemv('N', lastc, lastv - 1, 1.0, c + static_cast<blaslong>(ldc), ldc, v + incv,
                  incv, 0.0, work, 1);
            detail::daxpy_f(lastc, 1.0, c, 1, work, 1);
            detail::daxpy_f(lastc, -tau, work, 1, c, 1);
            detail::dger_f(lastc, lastv - 1, -tau, work, 1, v + incv, incv,
                           c + static_cast<blaslong>(ldc), ldc);
        }
    }
}

// ------------------------------------------------------------ DLARFT_LVL2
namespace {
void dlarft_lvl2(char direct, char storev, blasint n, blasint k, const double* v, blasint ldv,
                 const double* tau, double* t, blasint ldt) {
#define V(i, j) AE(v, ldv, i, j)
#define T(i, j) AE(t, ldt, i, j)
#define TAU(i) tau[(i)-1]
    if (n == 0) return;
    if (lsame(direct, 'F')) {
        blasint prevlastv = n;
        for (blasint i = 1; i <= k; ++i) {
            prevlastv = std::max(i, prevlastv);
            if (TAU(i) == 0.0) {
                for (blasint j = 1; j <= i; ++j) T(j, i) = 0.0;
            } else {
                blasint lastv;
                if (lsame(storev, 'C')) {
                    for (lastv = n; lastv >= i + 1; --lastv)
                        if (V(lastv, i) != 0.0) break;
                    for (blasint j = 1; j <= i - 1; ++j) T(j, i) = -TAU(i) * V(i, j);
                    const blasint j = std::min(lastv, prevlastv);
                    dgemv('T', j - i, i - 1, -TAU(i), &V(i + 1, 1), ldv, &V(i + 1, i), 1, 1.0,
                          &T(1, i), 1);
                } else {
                    for (lastv = n; lastv >= i + 1; --lastv)
                        if (V(i, lastv) != 0.0) break;
                    for (blasint j = 1; j <= i - 1; ++j) T(j, i) = -TAU(i) * V(j, i);
                    const blasint j = std::min(lastv, prevlastv);
                    dgemv('N', i - 1, j - i, -TAU(i), &V(1, i + 1), ldv, &V(i, i + 1), ldv, 1.0,
                          &T(1, i), 1);
                }
                detail::dtrmv_f('U', 'N', 'N', i - 1, t, ldt, &T(1, i), 1);
                T(i, i) = TAU(i);
                if (i > 1)
                    prevlastv = std::max(prevlastv, lastv);
                else
                    prevlastv = lastv;
            }
        }
    } else {
        not_reproduced("DLARFT with DIRECT = 'B'");
    }
#undef V
#undef T
#undef TAU
}
}  // namespace

// The recursive DLARFT of the LAPACK copy of OpenBLAS 0.3.33 (lapack-netlib/SRC/dlarft.f of that release): T of
// the first K/2 reflectors and of the others by recursion down to K = 1, then the coupling block, for DIRECT = 'F'
// and STOREV = 'C' (QR) or 'R' (LQ).
namespace {
void dlarft_recursive(char direct, char storev, blasint n, blasint k, const double* v, blasint ldv,
                      const double* tau, double* t, blasint ldt) {
#define V(i, j) AE(v, ldv, i, j)
#define T(i, j) AE(t, ldt, i, j)
    if (n == 0 || k == 0) return;
    if (n == 1 || k == 1) {
        T(1, 1) = tau[0];
        return;
    }
    const blasint l = k / 2;
    const bool dirf = lsame(direct, 'F');
    const bool colv = lsame(storev, 'C');
    if (dirf && colv) {
        dlarft_recursive(direct, storev, n, l, v, ldv, tau, t, ldt);
        dlarft_recursive(direct, storev, n - l, k - l, &V(l + 1, l + 1), ldv, &tau[l], &T(l + 1, l + 1), ldt);
        for (blasint j = 1; j <= l; ++j)
            for (blasint i = 1; i <= k - l; ++i) T(j, l + i) = V(l + i, j);
        detail::dtrmm_f('R', 'L', 'N', 'U', l, k - l, 1.0, &V(l + 1, l + 1), ldv, &T(1, l + 1), ldt);
        dgemm('T', 'N', l, k - l, n - k, 1.0, &V(k + 1, 1), ldv, &V(k + 1, l + 1), ldv, 1.0, &T(1, l + 1), ldt);
        detail::dtrmm_f('L', 'U', 'N', 'N', l, k - l, -1.0, t, ldt, &T(1, l + 1), ldt);
        detail::dtrmm_f('R', 'U', 'N', 'N', l, k - l, 1.0, &T(l + 1, l + 1), ldt, &T(1, l + 1), ldt);
    } else if (dirf) {
        dlarft_recursive(direct, storev, n, l, v, ldv, tau, t, ldt);
        dlarft_recursive(direct, storev, n - l, k - l, &V(l + 1, l + 1), ldv, &tau[l], &T(l + 1, l + 1), ldt);
        dlacpy('A', l, k - l, &V(1, l + 1), ldv, &T(1, l + 1), ldt);
        detail::dtrmm_f('R', 'U', 'T', 'U', l, k - l, 1.0, &V(l + 1, l + 1), ldv, &T(1, l + 1), ldt);
        dgemm('N', 'T', l, k - l, n - k, 1.0, &V(1, k + 1), ldv, &V(l + 1, k + 1), ldv, 1.0, &T(1, l + 1), ldt);
        detail::dtrmm_f('L', 'U', 'N', 'N', l, k - l, -1.0, t, ldt, &T(1, l + 1), ldt);
        detail::dtrmm_f('R', 'U', 'N', 'N', l, k - l, 1.0, &T(l + 1, l + 1), ldt, &T(1, l + 1), ldt);
    } else {
        not_reproduced("DLARFT with DIRECT = 'B'");
    }
#undef V
#undef T
}
}  // namespace

void dlarft(char direct, char storev, blasint n, blasint k, const double* v, blasint ldv,
            const double* tau, double* t, blasint ldt) {
    if (detail::cfg().version == 33) {
        dlarft_recursive(direct, storev, n, k, v, ldv, tau, t, ldt);
        return;
    }
    if (n == 0 || k == 0) return;
    if (n == 1 || k == 1) {
        t[0] = tau[0];
        return;
    }
    if (k < kNxLarft) {
        dlarft_lvl2(direct, storev, n, k, v, ldv, tau, t, ldt);
        return;
    }
    not_reproduced("recursive DLARFT (K >= 64)");
}

// ------------------------------------------------------------------ DLARFB
void dlarfb(char side, char trans, char direct, char storev, blasint m, blasint n, blasint k,
            const double* v, blasint ldv, const double* t, blasint ldt, double* c, blasint ldc,
            double* work, blasint ldwork) {
#define V(i, j) AE(v, ldv, i, j)
#define C(i, j) AE(c, ldc, i, j)
#define W(i, j) AE(work, ldwork, i, j)
    if (m <= 0 || n <= 0) return;
    const char transt = lsame(trans, 'N') ? 'T' : 'N';
    if (lsame(storev, 'C') && lsame(direct, 'F')) {
        if (lsame(side, 'L')) {
            for (blasint j = 1; j <= k; ++j) detail::dcopy_f(n, &C(j, 1), ldc, &W(1, j), 1);
            detail::dtrmm_f('R', 'L', 'N', 'U', n, k, 1.0, v, ldv, work, ldwork);
            if (m > k)
                dgemm('T', 'N', n, k, m - k, 1.0, &C(k + 1, 1), ldc, &V(k + 1, 1), ldv, 1.0, work,
                      ldwork);
            detail::dtrmm_f('R', 'U', transt, 'N', n, k, 1.0, t, ldt, work, ldwork);
            if (m > k)
                dgemm('N', 'T', m - k, n, k, -1.0, &V(k + 1, 1), ldv, work, ldwork, 1.0,
                      &C(k + 1, 1), ldc);
            detail::dtrmm_f('R', 'L', 'T', 'U', n, k, 1.0, v, ldv, work, ldwork);
            for (blasint j = 1; j <= k; ++j)
                for (blasint i = 1; i <= n; ++i) C(j, i) = C(j, i) - W(i, j);
        } else if (lsame(side, 'R')) {
            for (blasint j = 1; j <= k; ++j) detail::dcopy_f(m, &C(1, j), 1, &W(1, j), 1);
            detail::dtrmm_f('R', 'L', 'N', 'U', m, k, 1.0, v, ldv, work, ldwork);
            if (n > k)
                dgemm('N', 'N', m, k, n - k, 1.0, &C(1, k + 1), ldc, &V(k + 1, 1), ldv, 1.0, work,
                      ldwork);
            detail::dtrmm_f('R', 'U', trans, 'N', m, k, 1.0, t, ldt, work, ldwork);
            if (n > k)
                dgemm('N', 'T', m, n - k, k, -1.0, work, ldwork, &V(k + 1, 1), ldv, 1.0,
                      &C(1, k + 1), ldc);
            detail::dtrmm_f('R', 'L', 'T', 'U', m, k, 1.0, v, ldv, work, ldwork);
            for (blasint j = 1; j <= k; ++j)
                for (blasint i = 1; i <= m; ++i) C(i, j) = C(i, j) - W(i, j);
        }
    } else if (lsame(storev, 'R') && lsame(direct, 'F')) {
        if (lsame(side, 'L')) {
            for (blasint j = 1; j <= k; ++j) detail::dcopy_f(n, &C(j, 1), ldc, &W(1, j), 1);
            detail::dtrmm_f('R', 'U', 'T', 'U', n, k, 1.0, v, ldv, work, ldwork);
            if (m > k)
                dgemm('T', 'T', n, k, m - k, 1.0, &C(k + 1, 1), ldc, &V(1, k + 1), ldv, 1.0, work,
                      ldwork);
            detail::dtrmm_f('R', 'U', transt, 'N', n, k, 1.0, t, ldt, work, ldwork);
            if (m > k)
                dgemm('T', 'T', m - k, n, k, -1.0, &V(1, k + 1), ldv, work, ldwork, 1.0,
                      &C(k + 1, 1), ldc);
            detail::dtrmm_f('R', 'U', 'N', 'U', n, k, 1.0, v, ldv, work, ldwork);
            for (blasint j = 1; j <= k; ++j)
                for (blasint i = 1; i <= n; ++i) C(j, i) = C(j, i) - W(i, j);
        } else if (lsame(side, 'R')) {
            for (blasint j = 1; j <= k; ++j) detail::dcopy_f(m, &C(1, j), 1, &W(1, j), 1);
            detail::dtrmm_f('R', 'U', 'T', 'U', m, k, 1.0, v, ldv, work, ldwork);
            if (n > k)
                dgemm('N', 'T', m, k, n - k, 1.0, &C(1, k + 1), ldc, &V(1, k + 1), ldv, 1.0, work,
                      ldwork);
            detail::dtrmm_f('R', 'U', trans, 'N', m, k, 1.0, t, ldt, work, ldwork);
            if (n > k)
                dgemm('N', 'N', m, n - k, k, -1.0, work, ldwork, &V(1, k + 1), ldv, 1.0,
                      &C(1, k + 1), ldc);
            detail::dtrmm_f('R', 'U', 'N', 'U', m, k, 1.0, v, ldv, work, ldwork);
            for (blasint j = 1; j <= k; ++j)
                for (blasint i = 1; i <= m; ++i) C(i, j) = C(i, j) - W(i, j);
        }
    } else {
        not_reproduced("DLARFB with DIRECT = 'B'");
    }
#undef V
#undef C
#undef W
}

// ------------------------------------------------------- QR / LQ unblocked
void dgeqr2(blasint m, blasint n, double* a, blasint lda, double* tau, double* work,
            blasint* info) {
#define A(i, j) AE(a, lda, i, j)
    *info = 0;
    if (m < 0) *info = -1;
    else if (n < 0) *info = -2;
    else if (lda < std::max(1, m)) *info = -4;
    if (*info != 0) {
        detail::xerbla("DGEQR2", -*info);
        return;
    }
    const blasint k = std::min(m, n);
    for (blasint i = 1; i <= k; ++i) {
        dlarfg(m - i + 1, &A(i, i), &A(std::min(i + 1, m), i), 1, &tau[i - 1]);
        if (i < n) dlarf1f('L', m - i + 1, n - i, &A(i, i), 1, tau[i - 1], &A(i, i + 1), lda, work);
    }
}

void dgelq2(blasint m, blasint n, double* a, blasint lda, double* tau, double* work,
            blasint* info) {
    *info = 0;
    if (m < 0) *info = -1;
    else if (n < 0) *info = -2;
    else if (lda < std::max(1, m)) *info = -4;
    if (*info != 0) {
        detail::xerbla("DGELQ2", -*info);
        return;
    }
    const blasint k = std::min(m, n);
    for (blasint i = 1; i <= k; ++i) {
        dlarfg(n - i + 1, &A(i, i), &A(i, std::min(i + 1, n)), lda, &tau[i - 1]);
        if (i < m)
            dlarf1f('R', m - i, n - i + 1, &A(i, i), lda, tau[i - 1], &A(i + 1, i), lda, work);
    }
}

void dgeqrf(blasint m, blasint n, double* a, blasint lda, double* tau, double* work,
            blasint lwork, blasint* info) {
    const blasint k = std::min(m, n);
    *info = 0;
    blasint nb = kNb;
    const bool lquery = (lwork == -1);
    if (m < 0) *info = -1;
    else if (n < 0) *info = -2;
    else if (lda < std::max(1, m)) *info = -4;
    else if (!lquery) {
        if (lwork <= 0 || (m > 0 && lwork < std::max(1, n))) *info = -7;
    }
    if (*info != 0) {
        detail::xerbla("DGEQRF", -*info);
        return;
    } else if (lquery) {
        work[0] = (k == 0) ? 1 : static_cast<double>(n * nb);
        return;
    }
    if (k == 0) {
        work[0] = 1;
        return;
    }
    blasint nbmin = 2, nx = 0, iws = n;
    if (nb > 1 && nb < k) {
        nx = std::max(0, kNx);
        if (nx < k) {
            const blasint ldwork = n;
            iws = ldwork * nb;
            if (lwork < iws) {
                nb = lwork / ldwork;
                nbmin = std::max(2, kNbMin);
            }
        }
    }
    blasint i;
    blasint iinfo;
    if (nb >= nbmin && nb < k && nx < k) {
        // Use blocked code initially (LDWORK = N).
        const blasint ldwork = n;
        for (i = 1; i <= k - nx; i += nb) {
            const blasint ib = std::min(k - i + 1, nb);
            dgeqr2(m - i + 1, ib, &A(i, i), lda, &tau[i - 1], work, &iinfo);
            if (i + ib <= n) {
                dlarft('F', 'C', m - i + 1, ib, &A(i, i), lda, &tau[i - 1], work, ldwork);
                dlarfb('L', 'T', 'F', 'C', m - i + 1, n - i - ib + 1, ib, &A(i, i), lda, work, ldwork,
                       &A(i, i + ib), lda, &work[ib], ldwork);
            }
        }
    } else {
        i = 1;
    }
    if (i <= k) dgeqr2(m - i + 1, n - i + 1, &A(i, i), lda, &tau[i - 1], work, &iinfo);
    work[0] = iws;
}

void dgelqf(blasint m, blasint n, double* a, blasint lda, double* tau, double* work,
            blasint lwork, blasint* info) {
    const blasint k = std::min(m, n);
    *info = 0;
    blasint nb = kNb;
    const bool lquery = (lwork == -1);
    if (m < 0) *info = -1;
    else if (n < 0) *info = -2;
    else if (lda < std::max(1, m)) *info = -4;
    else if (!lquery) {
        if (lwork <= 0 || (n > 0 && lwork < std::max(1, m))) *info = -7;
    }
    if (*info != 0) {
        detail::xerbla("DGELQF", -*info);
        return;
    } else if (lquery) {
        work[0] = (k == 0) ? 1 : static_cast<double>(m * nb);
        return;
    }
    if (k == 0) {
        work[0] = 1;
        return;
    }
    blasint nbmin = 2, nx = 0, iws = m;
    if (nb > 1 && nb < k) {
        nx = std::max(0, kNx);
        if (nx < k) {
            const blasint ldwork = m;
            iws = ldwork * nb;
            if (lwork < iws) {
                nb = lwork / ldwork;
                nbmin = std::max(2, kNbMin);
            }
        }
    }
    blasint i;
    blasint iinfo;
    if (nb >= nbmin && nb < k && nx < k) {
        // Use blocked code initially (LDWORK = M).
        const blasint ldwork = m;
        for (i = 1; i <= k - nx; i += nb) {
            const blasint ib = std::min(k - i + 1, nb);
            dgelq2(ib, n - i + 1, &A(i, i), lda, &tau[i - 1], work, &iinfo);
            if (i + ib <= m) {
                dlarft('F', 'R', n - i + 1, ib, &A(i, i), lda, &tau[i - 1], work, ldwork);
                dlarfb('R', 'N', 'F', 'R', m - i - ib + 1, n - i + 1, ib, &A(i, i), lda, work, ldwork,
                       &A(i + ib, i), lda, &work[ib], ldwork);
            }
        }
    } else {
        i = 1;
    }
    if (i <= k) dgelq2(m - i + 1, n - i + 1, &A(i, i), lda, &tau[i - 1], work, &iinfo);
    work[0] = iws;
}

// ------------------------------------------------- generate Q (unblocked)
void dorg2r(blasint m, blasint n, blasint k, double* a, blasint lda, const double* tau,
            double* work, blasint* info) {
    *info = 0;
    if (m < 0) *info = -1;
    else if (n < 0 || n > m) *info = -2;
    else if (k < 0 || k > n) *info = -3;
    else if (lda < std::max(1, m)) *info = -5;
    if (*info != 0) {
        detail::xerbla("DORG2R", -*info);
        return;
    }
    if (n <= 0) return;
    for (blasint j = k + 1; j <= n; ++j) {
        for (blasint l = 1; l <= m; ++l) A(l, j) = 0.0;
        A(j, j) = 1.0;
    }
    for (blasint i = k; i >= 1; --i) {
        if (i < n) dlarf1f('L', m - i + 1, n - i, &A(i, i), 1, tau[i - 1], &A(i, i + 1), lda, work);
        if (i < m) detail::dscal_f(m - i, -tau[i - 1], &A(i + 1, i), 1);
        A(i, i) = 1.0 - tau[i - 1];
        for (blasint l = 1; l <= i - 1; ++l) A(l, i) = 0.0;
    }
}

void dorgl2(blasint m, blasint n, blasint k, double* a, blasint lda, const double* tau,
            double* work, blasint* info) {
    *info = 0;
    if (m < 0) *info = -1;
    else if (n < m) *info = -2;
    else if (k < 0 || k > m) *info = -3;
    else if (lda < std::max(1, m)) *info = -5;
    if (*info != 0) {
        detail::xerbla("DORGL2", -*info);
        return;
    }
    if (m <= 0) return;
    if (k < m) {
        for (blasint j = 1; j <= n; ++j) {
            for (blasint l = k + 1; l <= m; ++l) A(l, j) = 0.0;
            if (j > k && j <= m) A(j, j) = 1.0;
        }
    }
    for (blasint i = k; i >= 1; --i) {
        if (i < n) {
            if (i < m)
                dlarf1f('R', m - i, n - i + 1, &A(i, i), lda, tau[i - 1], &A(i + 1, i), lda, work);
            detail::dscal_f(n - i, -tau[i - 1], &A(i, i + 1), lda);
        }
        A(i, i) = 1.0 - tau[i - 1];
        for (blasint l = 1; l <= i - 1; ++l) A(i, l) = 0.0;
    }
}

void dorgqr(blasint m, blasint n, blasint k, double* a, blasint lda, const double* tau,
            double* work, blasint lwork, blasint* info) {
    *info = 0;
    blasint nb = kNb;
    const blasint lwkopt = std::max(1, n) * nb;
    work[0] = lwkopt;
    const bool lquery = (lwork == -1);
    if (m < 0) *info = -1;
    else if (n < 0 || n > m) *info = -2;
    else if (k < 0 || k > n) *info = -3;
    else if (lda < std::max(1, m)) *info = -5;
    else if (lwork < std::max(1, n) && !lquery) *info = -8;
    if (*info != 0) {
        detail::xerbla("DORGQR", -*info);
        return;
    } else if (lquery) {
        return;
    }
    if (n <= 0) {
        work[0] = 1;
        return;
    }
    blasint nbmin = 2, nx = 0, iws = n;
    if (nb > 1 && nb < k) {
        nx = std::max(0, kNx);
        if (nx < k) {
            const blasint ldwork = n;
            iws = ldwork * nb;
            if (lwork < iws) {
                nb = lwork / ldwork;
                nbmin = std::max(2, kNbMin);
            }
        }
    }
    blasint kk, ki = 0;
    const blasint ldwork = n;
    if (nb >= nbmin && nb < k && nx < k) {
        // Use blocked code after the last block. The first kk columns are handled by the block
        // method and the rest by the unblocked method; columns kk+1:n of rows 1:kk are set to zero.
        ki = ((k - nx - 1) / nb) * nb;
        kk = std::min(k, ki + nb);
        for (blasint j = kk + 1; j <= n; ++j)
            for (blasint i = 1; i <= kk; ++i) A(i, j) = 0.0;
    } else {
        kk = 0;
    }
    blasint iinfo;
    if (kk < n)
        dorg2r(m - kk, n - kk, k - kk, &A(kk + 1, kk + 1), lda, &tau[kk], work, &iinfo);
    if (kk > 0) {
        for (blasint i = ki + 1; i >= 1; i -= nb) {
            const blasint ib = std::min(nb, k - i + 1);
            if (i + ib <= n) {
                dlarft('F', 'C', m - i + 1, ib, &A(i, i), lda, &tau[i - 1], work, ldwork);
                dlarfb('L', 'N', 'F', 'C', m - i + 1, n - i - ib + 1, ib, &A(i, i), lda, work, ldwork,
                       &A(i, i + ib), lda, &work[ib], ldwork);
            }
            dorg2r(m - i + 1, ib, ib, &A(i, i), lda, &tau[i - 1], work, &iinfo);
            for (blasint j = i; j <= i + ib - 1; ++j)
                for (blasint l = 1; l <= i - 1; ++l) A(l, j) = 0.0;
        }
    }
    work[0] = iws;
}

void dorglq(blasint m, blasint n, blasint k, double* a, blasint lda, const double* tau,
            double* work, blasint lwork, blasint* info) {
    *info = 0;
    blasint nb = kNb;
    const blasint lwkopt = std::max(1, m) * nb;
    work[0] = lwkopt;
    const bool lquery = (lwork == -1);
    if (m < 0) *info = -1;
    else if (n < m) *info = -2;
    else if (k < 0 || k > m) *info = -3;
    else if (lda < std::max(1, m)) *info = -5;
    else if (lwork < std::max(1, m) && !lquery) *info = -8;
    if (*info != 0) {
        detail::xerbla("DORGLQ", -*info);
        return;
    } else if (lquery) {
        return;
    }
    if (m <= 0) {
        work[0] = 1;
        return;
    }
    blasint nbmin = 2, nx = 0, iws = m;
    if (nb > 1 && nb < k) {
        nx = std::max(0, kNx);
        if (nx < k) {
            const blasint ldwork = m;
            iws = ldwork * nb;
            if (lwork < iws) {
                nb = lwork / ldwork;
                nbmin = std::max(2, kNbMin);
            }
        }
    }
    blasint kk, ki = 0;
    const blasint ldwork = m;
    if (nb >= nbmin && nb < k && nx < k) {
        // Use blocked code after the last block. The first kk rows are handled by the block method
        // and the rest by the unblocked method; rows kk+1:m of columns 1:kk are set to zero.
        ki = ((k - nx - 1) / nb) * nb;
        kk = std::min(k, ki + nb);
        for (blasint j = 1; j <= kk; ++j)
            for (blasint i = kk + 1; i <= m; ++i) A(i, j) = 0.0;
    } else {
        kk = 0;
    }
    blasint iinfo;
    if (kk < m)
        dorgl2(m - kk, n - kk, k - kk, &A(kk + 1, kk + 1), lda, &tau[kk], work, &iinfo);
    if (kk > 0) {
        for (blasint i = ki + 1; i >= 1; i -= nb) {
            const blasint ib = std::min(nb, k - i + 1);
            if (i + ib <= m) {
                dlarft('F', 'R', n - i + 1, ib, &A(i, i), lda, &tau[i - 1], work, ldwork);
                dlarfb('R', 'T', 'F', 'R', m - i - ib + 1, n - i + 1, ib, &A(i, i), lda, work, ldwork,
                       &A(i + ib, i), lda, &work[ib], ldwork);
            }
            dorgl2(ib, n - i + 1, ib, &A(i, i), lda, &tau[i - 1], work, &iinfo);
            for (blasint j = 1; j <= i - 1; ++j)
                for (blasint l = i; l <= i + ib - 1; ++l) A(l, j) = 0.0;
        }
    }
    work[0] = iws;
}

// ------------------------------------------------------ bidiagonalisation
void dgebd2(blasint m, blasint n, double* a, blasint lda, double* d, double* e, double* tauq,
            double* taup, double* work, blasint* info) {
    *info = 0;
    if (m < 0) *info = -1;
    else if (n < 0) *info = -2;
    else if (lda < std::max(1, m)) *info = -4;
    if (*info < 0) {
        detail::xerbla("DGEBD2", -*info);
        return;
    }
    if (m >= n) {
        for (blasint i = 1; i <= n; ++i) {
            dlarfg(m - i + 1, &A(i, i), &A(std::min(i + 1, m), i), 1, &tauq[i - 1]);
            d[i - 1] = A(i, i);
            if (i < n)
                dlarf1f('L', m - i + 1, n - i, &A(i, i), 1, tauq[i - 1], &A(i, i + 1), lda, work);
            if (i < n) {
                dlarfg(n - i, &A(i, i + 1), &A(i, std::min(i + 2, n)), lda, &taup[i - 1]);
                e[i - 1] = A(i, i + 1);
                dlarf1f('R', m - i, n - i, &A(i, i + 1), lda, taup[i - 1], &A(i + 1, i + 1), lda,
                        work);
            } else {
                taup[i - 1] = 0.0;
            }
        }
    } else {
        for (blasint i = 1; i <= m; ++i) {
            dlarfg(n - i + 1, &A(i, i), &A(i, std::min(i + 1, n)), lda, &taup[i - 1]);
            d[i - 1] = A(i, i);
            if (i < m)
                dlarf1f('R', m - i, n - i + 1, &A(i, i), lda, taup[i - 1], &A(i + 1, i), lda, work);
            if (i < m) {
                dlarfg(m - i, &A(i + 1, i), &A(std::min(i + 2, m), i), 1, &tauq[i - 1]);
                e[i - 1] = A(i + 1, i);
                dlarf1f('L', m - i, n - i, &A(i + 1, i), 1, tauq[i - 1], &A(i + 1, i + 1), lda,
                        work);
            } else {
                tauq[i - 1] = 0.0;
            }
        }
    }
}

void dlabrd(blasint m, blasint n, blasint nb, double* a, blasint lda, double* d, double* e,
            double* tauq, double* taup, double* x, blasint ldx, double* y, blasint ldy) {
#define X(i, j) AE(x, ldx, i, j)
#define Y(i, j) AE(y, ldy, i, j)
    if (m <= 0 || n <= 0) return;
    if (m >= n) {
        // Reduce to upper bidiagonal form.
        for (blasint i = 1; i <= nb; ++i) {
            // Update A(i:m,i).
            dgemv('N', m - i + 1, i - 1, -1.0, &A(i, 1), lda, &Y(i, 1), ldy, 1.0, &A(i, i), 1);
            dgemv('N', m - i + 1, i - 1, -1.0, &X(i, 1), ldx, &A(1, i), 1, 1.0, &A(i, i), 1);
            // Generate reflection Q(i) to annihilate A(i+1:m,i).
            dlarfg(m - i + 1, &A(i, i), &A(std::min(i + 1, m), i), 1, &tauq[i - 1]);
            d[i - 1] = A(i, i);
            if (i < n) {
                A(i, i) = 1.0;
                // Compute Y(i+1:n,i).
                dgemv('T', m - i + 1, n - i, 1.0, &A(i, i + 1), lda, &A(i, i), 1, 0.0, &Y(i + 1, i), 1);
                dgemv('T', m - i + 1, i - 1, 1.0, &A(i, 1), lda, &A(i, i), 1, 0.0, &Y(1, i), 1);
                dgemv('N', n - i, i - 1, -1.0, &Y(i + 1, 1), ldy, &Y(1, i), 1, 1.0, &Y(i + 1, i), 1);
                dgemv('T', m - i + 1, i - 1, 1.0, &X(i, 1), ldx, &A(i, i), 1, 0.0, &Y(1, i), 1);
                dgemv('T', i - 1, n - i, -1.0, &A(1, i + 1), lda, &Y(1, i), 1, 1.0, &Y(i + 1, i), 1);
                detail::dscal_f(n - i, tauq[i - 1], &Y(i + 1, i), 1);
                // Update A(i,i+1:n).
                dgemv('N', n - i, i, -1.0, &Y(i + 1, 1), ldy, &A(i, 1), lda, 1.0, &A(i, i + 1), lda);
                dgemv('T', i - 1, n - i, -1.0, &A(1, i + 1), lda, &X(i, 1), ldx, 1.0, &A(i, i + 1), lda);
                // Generate reflection P(i) to annihilate A(i,i+2:n).
                dlarfg(n - i, &A(i, i + 1), &A(i, std::min(i + 2, n)), lda, &taup[i - 1]);
                e[i - 1] = A(i, i + 1);
                A(i, i + 1) = 1.0;
                // Compute X(i+1:m,i).
                dgemv('N', m - i, n - i, 1.0, &A(i + 1, i + 1), lda, &A(i, i + 1), lda, 0.0, &X(i + 1, i),
                      1);
                dgemv('T', n - i, i, 1.0, &Y(i + 1, 1), ldy, &A(i, i + 1), lda, 0.0, &X(1, i), 1);
                dgemv('N', m - i, i, -1.0, &A(i + 1, 1), lda, &X(1, i), 1, 1.0, &X(i + 1, i), 1);
                dgemv('N', i - 1, n - i, 1.0, &A(1, i + 1), lda, &A(i, i + 1), lda, 0.0, &X(1, i), 1);
                dgemv('N', m - i, i - 1, -1.0, &X(i + 1, 1), ldx, &X(1, i), 1, 1.0, &X(i + 1, i), 1);
                detail::dscal_f(m - i, taup[i - 1], &X(i + 1, i), 1);
            }
        }
    } else {
        // Reduce to lower bidiagonal form.
        for (blasint i = 1; i <= nb; ++i) {
            // Update A(i,i:n).
            dgemv('N', n - i + 1, i - 1, -1.0, &Y(i, 1), ldy, &A(i, 1), lda, 1.0, &A(i, i), lda);
            dgemv('T', i - 1, n - i + 1, -1.0, &A(1, i), lda, &X(i, 1), ldx, 1.0, &A(i, i), lda);
            // Generate reflection P(i) to annihilate A(i,i+1:n).
            dlarfg(n - i + 1, &A(i, i), &A(i, std::min(i + 1, n)), lda, &taup[i - 1]);
            d[i - 1] = A(i, i);
            if (i < m) {
                A(i, i) = 1.0;
                // Compute X(i+1:m,i).
                dgemv('N', m - i, n - i + 1, 1.0, &A(i + 1, i), lda, &A(i, i), lda, 0.0, &X(i + 1, i), 1);
                dgemv('T', n - i + 1, i - 1, 1.0, &Y(i, 1), ldy, &A(i, i), lda, 0.0, &X(1, i), 1);
                dgemv('N', m - i, i - 1, -1.0, &A(i + 1, 1), lda, &X(1, i), 1, 1.0, &X(i + 1, i), 1);
                dgemv('N', i - 1, n - i + 1, 1.0, &A(1, i), lda, &A(i, i), lda, 0.0, &X(1, i), 1);
                dgemv('N', m - i, i - 1, -1.0, &X(i + 1, 1), ldx, &X(1, i), 1, 1.0, &X(i + 1, i), 1);
                detail::dscal_f(m - i, taup[i - 1], &X(i + 1, i), 1);
                // Update A(i+1:m,i).
                dgemv('N', m - i, i - 1, -1.0, &A(i + 1, 1), lda, &Y(i, 1), ldy, 1.0, &A(i + 1, i), 1);
                dgemv('N', m - i, i, -1.0, &X(i + 1, 1), ldx, &A(1, i), 1, 1.0, &A(i + 1, i), 1);
                // Generate reflection Q(i) to annihilate A(i+2:m,i).
                dlarfg(m - i, &A(i + 1, i), &A(std::min(i + 2, m), i), 1, &tauq[i - 1]);
                e[i - 1] = A(i + 1, i);
                A(i + 1, i) = 1.0;
                // Compute Y(i+1:n,i).
                dgemv('T', m - i, n - i, 1.0, &A(i + 1, i + 1), lda, &A(i + 1, i), 1, 0.0, &Y(i + 1, i), 1);
                dgemv('T', m - i, i - 1, 1.0, &A(i + 1, 1), lda, &A(i + 1, i), 1, 0.0, &Y(1, i), 1);
                dgemv('N', n - i, i - 1, -1.0, &Y(i + 1, 1), ldy, &Y(1, i), 1, 1.0, &Y(i + 1, i), 1);
                dgemv('T', m - i, i, 1.0, &X(i + 1, 1), ldx, &A(i + 1, i), 1, 0.0, &Y(1, i), 1);
                dgemv('T', i, n - i, -1.0, &A(1, i + 1), lda, &Y(1, i), 1, 1.0, &Y(i + 1, i), 1);
                detail::dscal_f(n - i, tauq[i - 1], &Y(i + 1, i), 1);
            }
        }
    }
#undef X
#undef Y
}

void dgebrd(blasint m, blasint n, double* a, blasint lda, double* d, double* e, double* tauq,
            double* taup, double* work, blasint lwork, blasint* info) {
    *info = 0;
    const blasint minmn = std::min(m, n);
    blasint lwkmin, lwkopt, nb = 1;
    if (minmn == 0) {
        lwkmin = 1;
        lwkopt = 1;
    } else {
        lwkmin = std::max(m, n);
        nb = std::max(1, kNb);
        lwkopt = (m + n) * nb;
    }
    work[0] = static_cast<double>(lwkopt);
    const bool lquery = (lwork == -1);
    if (m < 0) *info = -1;
    else if (n < 0) *info = -2;
    else if (lda < std::max(1, m)) *info = -4;
    else if (lwork < lwkmin && !lquery) *info = -10;
    if (*info < 0) {
        detail::xerbla("DGEBRD", -*info);
        return;
    } else if (lquery) {
        return;
    }
    if (minmn == 0) {
        work[0] = 1;
        return;
    }
    blasint ws = std::max(m, n);
    blasint nx;
    if (nb > 1 && nb < minmn) {
        nx = std::max(nb, kNx);
        if (nx < minmn) {
            ws = lwkopt;
            if (lwork < ws) {
                const blasint nbmin = kNbMin;
                if (lwork >= (m + n) * nbmin) {
                    nb = lwork / (m + n);
                } else {
                    nb = 1;
                    nx = minmn;
                }
            }
        }
    } else {
        nx = minmn;
    }
    // Reduce rows and columns i:i+nb-1 to bidiagonal form and return the matrices X and Y that
    // are needed to update the unreduced part of the matrix, then the update
    // A := A - V*Y**T - X*U**T of the trailing submatrix.
    const blasint ldwrkx = m;
    const blasint ldwrky = n;
    double* const wx = work;
    double* const wy = work + static_cast<blaslong>(ldwrkx) * nb;
    blasint i;
    for (i = 1; i <= minmn - nx; i += nb) {
        dlabrd(m - i + 1, n - i + 1, nb, &A(i, i), lda, &d[i - 1], &e[i - 1], &tauq[i - 1],
               &taup[i - 1], wx, ldwrkx, wy, ldwrky);
        dgemm('N', 'T', m - i - nb + 1, n - i - nb + 1, nb, -1.0, &A(i + nb, i), lda, wy + nb, ldwrky,
              1.0, &A(i + nb, i + nb), lda);
        dgemm('N', 'N', m - i - nb + 1, n - i - nb + 1, nb, -1.0, wx + nb, ldwrkx, &A(i, i + nb), lda,
              1.0, &A(i + nb, i + nb), lda);
        // Copy diagonal and off-diagonal elements of B back into A.
        if (m >= n) {
            for (blasint j = i; j <= i + nb - 1; ++j) {
                A(j, j) = d[j - 1];
                A(j, j + 1) = e[j - 1];
            }
        } else {
            for (blasint j = i; j <= i + nb - 1; ++j) {
                A(j, j) = d[j - 1];
                A(j + 1, j) = e[j - 1];
            }
        }
    }
    // Use unblocked code to reduce the remainder of the matrix.
    blasint iinfo;
    dgebd2(m - i + 1, n - i + 1, &A(i, i), lda, &d[i - 1], &e[i - 1], &tauq[i - 1], &taup[i - 1],
           work, &iinfo);
    work[0] = ws;
}

// ------------------------------------------------------ apply Q (unblocked)
void dorm2r(char side, char trans, blasint m, blasint n, blasint k, const double* a, blasint lda,
            const double* tau, double* c, blasint ldc, double* work, blasint* info) {
    *info = 0;
    const bool left = lsame(side, 'L');
    const bool notran = lsame(trans, 'N');
    const blasint nq = left ? m : n;
    if (!left && !lsame(side, 'R')) *info = -1;
    else if (!notran && !lsame(trans, 'T')) *info = -2;
    else if (m < 0) *info = -3;
    else if (n < 0) *info = -4;
    else if (k < 0 || k > nq) *info = -5;
    else if (lda < std::max(1, nq)) *info = -7;
    else if (ldc < std::max(1, m)) *info = -10;
    if (*info != 0) {
        detail::xerbla("DORM2R", -*info);
        return;
    }
    if (m == 0 || n == 0 || k == 0) return;
    blasint i1, i2, i3;
    if ((left && !notran) || (!left && notran)) {
        i1 = 1;
        i2 = k;
        i3 = 1;
    } else {
        i1 = k;
        i2 = 1;
        i3 = -1;
    }
    blasint mi = 0, ni = 0, ic = 1, jc = 1;
    if (left) {
        ni = n;
        jc = 1;
    } else {
        mi = m;
        ic = 1;
    }
    for (blasint i = i1; i3 > 0 ? i <= i2 : i >= i2; i += i3) {
        if (left) {
            mi = m - i + 1;
            ic = i;
        } else {
            ni = n - i + 1;
            jc = i;
        }
        dlarf1f(side, mi, ni, &AE(a, lda, i, i), 1, tau[i - 1], &AE(c, ldc, ic, jc), ldc, work);
    }
}

void dorml2(char side, char trans, blasint m, blasint n, blasint k, const double* a, blasint lda,
            const double* tau, double* c, blasint ldc, double* work, blasint* info) {
    *info = 0;
    const bool left = lsame(side, 'L');
    const bool notran = lsame(trans, 'N');
    const blasint nq = left ? m : n;
    if (!left && !lsame(side, 'R')) *info = -1;
    else if (!notran && !lsame(trans, 'T')) *info = -2;
    else if (m < 0) *info = -3;
    else if (n < 0) *info = -4;
    else if (k < 0 || k > nq) *info = -5;
    else if (lda < std::max(1, k)) *info = -7;
    else if (ldc < std::max(1, m)) *info = -10;
    if (*info != 0) {
        detail::xerbla("DORML2", -*info);
        return;
    }
    if (m == 0 || n == 0 || k == 0) return;
    blasint i1, i2, i3;
    if ((left && notran) || (!left && !notran)) {
        i1 = 1;
        i2 = k;
        i3 = 1;
    } else {
        i1 = k;
        i2 = 1;
        i3 = -1;
    }
    blasint mi = 0, ni = 0, ic = 1, jc = 1;
    if (left) {
        ni = n;
        jc = 1;
    } else {
        mi = m;
        ic = 1;
    }
    for (blasint i = i1; i3 > 0 ? i <= i2 : i >= i2; i += i3) {
        if (left) {
            mi = m - i + 1;
            ic = i;
        } else {
            ni = n - i + 1;
            jc = i;
        }
        dlarf1f(side, mi, ni, &AE(a, lda, i, i), lda, tau[i - 1], &AE(c, ldc, ic, jc), ldc, work);
    }
}

// ------------------------------------------------------- apply Q (blocked)
namespace {
constexpr blasint kNbMax = 64, kLdt = kNbMax + 1, kTsize = kLdt * kNbMax;
}  // namespace

void dormqr(char side, char trans, blasint m, blasint n, blasint k, const double* a, blasint lda,
            const double* tau, double* c, blasint ldc, double* work, blasint lwork,
            blasint* info) {
    *info = 0;
    const bool left = lsame(side, 'L');
    const bool notran = lsame(trans, 'N');
    const bool lquery = (lwork == -1);
    blasint nq, nw;
    if (left) {
        nq = m;
        nw = std::max(1, n);
    } else {
        nq = n;
        nw = std::max(1, m);
    }
    if (!left && !lsame(side, 'R')) *info = -1;
    else if (!notran && !lsame(trans, 'T')) *info = -2;
    else if (m < 0) *info = -3;
    else if (n < 0) *info = -4;
    else if (k < 0 || k > nq) *info = -5;
    else if (lda < std::max(1, nq)) *info = -7;
    else if (ldc < std::max(1, m)) *info = -10;
    else if (lwork < nw && !lquery) *info = -12;
    blasint nb = 0, lwkopt = 0;
    // (the T block: a fixed TSIZE = LDT * NBMAX in the LAPACK copy of OpenBLAS 0.3.33, LDT * NB in that of 0.3.34)
    const bool fixed_t = detail::cfg().version == 33;
    if (*info == 0) {
        nb = std::min(kNbMax, kNb);
        lwkopt = nw * nb + (fixed_t ? kTsize : kLdt * nb);
        work[0] = lwkopt;
    }
    if (*info != 0) {
        detail::xerbla("DORMQR", -*info);
        return;
    } else if (lquery) {
        return;
    }
    if (m == 0 || n == 0 || k == 0) {
        work[0] = 1;
        return;
    }
    blasint nbmin = 2;
    const blasint ldwork = nw;
    if (nb > 1 && nb < k) {
        if (lwork < lwkopt) {
            nb = fixed_t ? (lwork - kTsize) / ldwork : lwork / (ldwork + kLdt);
            nbmin = std::max(2, kNbMin);
        }
    }
    blasint iinfo;
    if (nb < nbmin || nb >= k) {
        dorm2r(side, trans, m, n, k, a, lda, tau, c, ldc, work, &iinfo);
    } else {
        const blasint iwt = 1 + nw * nb;
        blasint i1, i2, i3;
        if ((left && !notran) || (!left && notran)) {
            i1 = 1;
            i2 = k;
            i3 = nb;
        } else {
            i1 = ((k - 1) / nb) * nb + 1;
            i2 = 1;
            i3 = -nb;
        }
        blasint mi = 0, ni = 0, ic = 1, jc = 1;
        if (left) {
            ni = n;
            jc = 1;
        } else {
            mi = m;
            ic = 1;
        }
        for (blasint i = i1; i3 > 0 ? i <= i2 : i >= i2; i += i3) {
            const blasint ib = std::min(nb, k - i + 1);
            dlarft('F', 'C', nq - i + 1, ib, &AE(a, lda, i, i), lda, &tau[i - 1], &work[iwt - 1],
                   kLdt);
            if (left) {
                mi = m - i + 1;
                ic = i;
            } else {
                ni = n - i + 1;
                jc = i;
            }
            dlarfb(side, trans, 'F', 'C', mi, ni, ib, &AE(a, lda, i, i), lda, &work[iwt - 1], kLdt,
                   &AE(c, ldc, ic, jc), ldc, work, ldwork);
        }
    }
    work[0] = lwkopt;
}

void dormlq(char side, char trans, blasint m, blasint n, blasint k, const double* a, blasint lda,
            const double* tau, double* c, blasint ldc, double* work, blasint lwork,
            blasint* info) {
    *info = 0;
    const bool left = lsame(side, 'L');
    const bool notran = lsame(trans, 'N');
    const bool lquery = (lwork == -1);
    blasint nq, nw;
    if (left) {
        nq = m;
        nw = std::max(1, n);
    } else {
        nq = n;
        nw = std::max(1, m);
    }
    if (!left && !lsame(side, 'R')) *info = -1;
    else if (!notran && !lsame(trans, 'T')) *info = -2;
    else if (m < 0) *info = -3;
    else if (n < 0) *info = -4;
    else if (k < 0 || k > nq) *info = -5;
    else if (lda < std::max(1, k)) *info = -7;
    else if (ldc < std::max(1, m)) *info = -10;
    else if (lwork < nw && !lquery) *info = -12;
    blasint nb = 0, lwkopt = 0;
    // (the T block: a fixed TSIZE = LDT * NBMAX in the LAPACK copy of OpenBLAS 0.3.33, LDT * NB in that of 0.3.34)
    const bool fixed_t = detail::cfg().version == 33;
    if (*info == 0) {
        nb = std::min(kNbMax, kNb);
        lwkopt = nw * nb + (fixed_t ? kTsize : kLdt * nb);
        work[0] = lwkopt;
    }
    if (*info != 0) {
        detail::xerbla("DORMLQ", -*info);
        return;
    } else if (lquery) {
        return;
    }
    if (m == 0 || n == 0 || k == 0) {
        work[0] = 1;
        return;
    }
    blasint nbmin = 2;
    const blasint ldwork = nw;
    if (nb > 1 && nb < k) {
        if (lwork < lwkopt) {
            nb = fixed_t ? (lwork - kTsize) / ldwork : lwork / (ldwork + kLdt);
            nbmin = std::max(2, kNbMin);
        }
    }
    blasint iinfo;
    if (nb < nbmin || nb >= k) {
        dorml2(side, trans, m, n, k, a, lda, tau, c, ldc, work, &iinfo);
    } else {
        const blasint iwt = 1 + nw * nb;
        blasint i1, i2, i3;
        if ((left && notran) || (!left && !notran)) {
            i1 = 1;
            i2 = k;
            i3 = nb;
        } else {
            i1 = ((k - 1) / nb) * nb + 1;
            i2 = 1;
            i3 = -nb;
        }
        blasint mi = 0, ni = 0, ic = 1, jc = 1;
        if (left) {
            ni = n;
            jc = 1;
        } else {
            mi = m;
            ic = 1;
        }
        const char transt = notran ? 'T' : 'N';
        for (blasint i = i1; i3 > 0 ? i <= i2 : i >= i2; i += i3) {
            const blasint ib = std::min(nb, k - i + 1);
            dlarft('F', 'R', nq - i + 1, ib, &AE(a, lda, i, i), lda, &tau[i - 1], &work[iwt - 1],
                   kLdt);
            if (left) {
                mi = m - i + 1;
                ic = i;
            } else {
                ni = n - i + 1;
                jc = i;
            }
            dlarfb(side, transt, 'F', 'R', mi, ni, ib, &AE(a, lda, i, i), lda, &work[iwt - 1],
                   kLdt, &AE(c, ldc, ic, jc), ldc, work, ldwork);
        }
    }
    work[0] = lwkopt;
}

void dormbr(char vect, char side, char trans, blasint m, blasint n, blasint k, const double* a,
            blasint lda, const double* tau, double* c, blasint ldc, double* work, blasint lwork,
            blasint* info) {
    *info = 0;
    const bool applyq = lsame(vect, 'Q');
    const bool left = lsame(side, 'L');
    const bool notran = lsame(trans, 'N');
    const bool lquery = (lwork == -1);
    blasint nq, nw;
    if (left) {
        nq = m;
        nw = std::max(1, n);
    } else {
        nq = n;
        nw = std::max(1, m);
    }
    if (!applyq && !lsame(vect, 'P')) *info = -1;
    else if (!left && !lsame(side, 'R')) *info = -2;
    else if (!notran && !lsame(trans, 'T')) *info = -3;
    else if (m < 0) *info = -4;
    else if (n < 0) *info = -5;
    else if (k < 0) *info = -6;
    else if ((applyq && lda < std::max(1, nq)) || (!applyq && lda < std::max(1, std::min(nq, k))))
        *info = -8;
    else if (ldc < std::max(1, m)) *info = -11;
    else if (lwork < nw && !lquery) *info = -13;
    blasint lwkopt = 0;
    if (*info == 0) {
        const blasint nb = kNb;  // ILAENV(1, 'DORMQR'/'DORMLQ', ...)
        lwkopt = nw * nb;
        work[0] = lwkopt;
    }
    if (*info != 0) {
        detail::xerbla("DORMBR", -*info);
        return;
    } else if (lquery) {
        return;
    }
    work[0] = 1;
    if (m == 0 || n == 0) return;
    blasint iinfo;
    if (applyq) {
        if (nq >= k) {
            dormqr(side, trans, m, n, k, a, lda, tau, c, ldc, work, lwork, &iinfo);
        } else if (nq > 1) {
            blasint mi, ni, i1, i2;
            if (left) {
                mi = m - 1;
                ni = n;
                i1 = 2;
                i2 = 1;
            } else {
                mi = m;
                ni = n - 1;
                i1 = 1;
                i2 = 2;
            }
            dormqr(side, trans, mi, ni, nq - 1, &AE(a, lda, 2, 1), lda, tau, &AE(c, ldc, i1, i2),
                   ldc, work, lwork, &iinfo);
        }
    } else {
        const char transt = notran ? 'T' : 'N';
        if (nq > k) {
            dormlq(side, transt, m, n, k, a, lda, tau, c, ldc, work, lwork, &iinfo);
        } else if (nq > 1) {
            blasint mi, ni, i1, i2;
            if (left) {
                mi = m - 1;
                ni = n;
                i1 = 2;
                i2 = 1;
            } else {
                mi = m;
                ni = n - 1;
                i1 = 1;
                i2 = 2;
            }
            dormlq(side, transt, mi, ni, nq - 1, &AE(a, lda, 1, 2), lda, tau, &AE(c, ldc, i1, i2),
                   ldc, work, lwork, &iinfo);
        }
    }
    work[0] = lwkopt;
}

#undef A
#undef AE

}  // namespace lapack
}  // namespace tnx_ob033
