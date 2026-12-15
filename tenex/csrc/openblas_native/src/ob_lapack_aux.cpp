// LAPACK auxiliaries of the DGESDD call tree (LAPACK 3.12.0 as shipped in
// OpenBLAS 0.3.34 lapack-netlib): DLAMCH, DLAPY2, DISNAN, DROUNDUP_LWORK,
// ILADLC, ILADLR, DLACPY, DLASET, DLASCL, DLANGE('M'), DLANST('M'), and the
// BLAS wrappers that route LAPACK's BLAS calls through the reproduced
// OpenBLAS interfaces. Statement-by-statement ports; compile with
// -ffp-contract=off.
//
// Ported from LAPACK (modified BSD; Univ. of Tennessee, Univ. of California
// Berkeley, Univ. of Colorado Denver, NAG Ltd.). See THIRD_PARTY_NOTICES.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <limits>

#include "ob_lapack_internal.h"

namespace tnx_ob033 {
namespace lapack {

namespace {
inline char up(char c) { return (c >= 'a' && c <= 'z') ? static_cast<char>(c - 32) : c; }
}  // namespace

void dgemm(char ta, char tb, blasint m, blasint n, blasint k, double alpha, const double* a,
           blasint lda, const double* b, blasint ldb, double beta, double* c, blasint ldc) {
    detail::dgemm_entry(&ta, &tb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc, 1, 1);
}

void dgemv(char trans, blasint m, blasint n, double alpha, const double* a, blasint lda,
           const double* x, blasint incx, double beta, double* y, blasint incy) {
    detail::dgemv_entry(&trans, &m, &n, &alpha, a, &lda, x, &incx, &beta, y, &incy, 1);
}

// DLAMCH (INSTALL/dlamch.f, Fortran intrinsics): eps = EPSILON(0d0)*0.5.
double dlamch(char cmach) {
    const double eps = DBL_EPSILON * 0.5;
    switch (up(cmach)) {
        case 'E': return eps;
        case 'S': {
            double sfmin = std::numeric_limits<double>::min();
            const double small = 1.0 / std::numeric_limits<double>::max();
            if (small >= sfmin) sfmin = small * (1.0 + eps);
            return sfmin;
        }
        case 'B': return 2.0;
        case 'P': return eps * 2.0;
        case 'N': return 53.0;
        case 'R': return 1.0;
        case 'M': return -1021.0;
        case 'U': return std::numeric_limits<double>::min();
        case 'L': return 1024.0;
        case 'O': return std::numeric_limits<double>::max();
        default: return 0.0;
    }
}

bool disnan(double x) { return x != x; }

double dlapy2(double x, double y) {
    const bool x_is_nan = disnan(x), y_is_nan = disnan(y);
    double r = 0.0;
    if (x_is_nan) r = x;
    if (y_is_nan) r = y;
    const double hugeval = dlamch('O');
    if (!(x_is_nan || y_is_nan)) {
        const double xabs = std::fabs(x), yabs = std::fabs(y);
        const double w = std::max(xabs, yabs);
        const double z = std::min(xabs, yabs);
        if (z == 0.0 || w > hugeval) {
            r = w;
        } else {
            const double q = z / w;
            r = w * std::sqrt(1.0 + q * q);
        }
    }
    return r;
}

double droundup_lwork(blasint lwork) {
    double r = static_cast<double>(lwork);
    if (static_cast<blasint>(r) < lwork) r = r * (1.0 + DBL_EPSILON);
    return r;
}

#define A_(i, j) a[((i)-1) + static_cast<blaslong>((j)-1) * lda]

blasint iladlc(blasint m, blasint n, const double* a, blasint lda) {
    if (n == 0) return n;
    if (A_(1, n) != 0.0 || A_(m, n) != 0.0) return n;
    blasint col;
    for (col = n; col >= 1; --col)
        for (blasint i = 1; i <= m; ++i)
            if (A_(i, col) != 0.0) return col;
    return col;  // 0
}

blasint iladlr(blasint m, blasint n, const double* a, blasint lda) {
    if (m == 0) return m;
    if (A_(m, 1) != 0.0 || A_(m, n) != 0.0) return m;
    blasint r = 0;
    for (blasint j = 1; j <= n; ++j) {
        blasint i = m;
        while (A_(std::max(i, 1), j) == 0.0 && i >= 1) --i;
        r = std::max(r, i);
    }
    return r;
}

void dlacpy(char uplo, blasint m, blasint n, const double* a, blasint lda, double* b, blasint ldb) {
#define B_(i, j) b[((i)-1) + static_cast<blaslong>((j)-1) * ldb]
    uplo = up(uplo);
    if (uplo == 'U') {
        for (blasint j = 1; j <= n; ++j)
            for (blasint i = 1; i <= std::min(j, m); ++i) B_(i, j) = A_(i, j);
    } else if (uplo == 'L') {
        for (blasint j = 1; j <= n; ++j)
            for (blasint i = j; i <= m; ++i) B_(i, j) = A_(i, j);
    } else {
        for (blasint j = 1; j <= n; ++j)
            for (blasint i = 1; i <= m; ++i) B_(i, j) = A_(i, j);
    }
#undef B_
}

void dlaset(char uplo, blasint m, blasint n, double alpha, double beta, double* a, blasint lda) {
    uplo = up(uplo);
    if (uplo == 'U') {
        for (blasint j = 2; j <= n; ++j)
            for (blasint i = 1; i <= std::min(j - 1, m); ++i) A_(i, j) = alpha;
    } else if (uplo == 'L') {
        for (blasint j = 1; j <= std::min(m, n); ++j)
            for (blasint i = j + 1; i <= m; ++i) A_(i, j) = alpha;
    } else {
        for (blasint j = 1; j <= n; ++j)
            for (blasint i = 1; i <= m; ++i) A_(i, j) = alpha;
    }
    for (blasint i = 1; i <= std::min(m, n); ++i) A_(i, i) = beta;
}

void dlascl(char type, blasint kl, blasint ku, double cfrom, double cto, blasint m, blasint n,
            double* a, blasint lda, blasint* info) {
    type = up(type);
    int itype;
    switch (type) {
        case 'G': itype = 0; break;
        case 'L': itype = 1; break;
        case 'U': itype = 2; break;
        case 'H': itype = 3; break;
        case 'B': itype = 4; break;
        case 'Q': itype = 5; break;
        case 'Z': itype = 6; break;
        default: itype = -1;
    }
    *info = 0;
    if (itype == -1) *info = -1;
    else if (cfrom == 0.0 || disnan(cfrom)) *info = -4;
    else if (disnan(cto)) *info = -5;
    else if (m < 0) *info = -6;
    else if (n < 0 || (itype == 4 && n != m) || (itype == 5 && n != m)) *info = -7;
    else if (itype <= 3 && lda < std::max(1, m)) *info = -9;
    else if (itype >= 4) {
        if (kl < 0 || kl > std::max(m - 1, 0)) *info = -2;
        else if (ku < 0 || ku > std::max(n - 1, 0) || ((itype == 4 || itype == 5) && kl != ku))
            *info = -3;
        else if ((itype == 4 && lda < kl + 1) || (itype == 5 && lda < ku + 1) ||
                 (itype == 6 && lda < 2 * kl + ku + 1))
            *info = -9;
    }
    if (*info != 0) {
        detail::xerbla("DLASCL", -*info);
        return;
    }
    if (n == 0 || m == 0) return;
    const double smlnum = dlamch('S');
    const double bignum = 1.0 / smlnum;
    double cfromc = cfrom, ctoc = cto;
    bool done;
    do {
        const double cfrom1 = cfromc * smlnum;
        double mul, cto1;
        if (cfrom1 == cfromc) {
            mul = ctoc / cfromc;
            done = true;
            cto1 = ctoc;
        } else {
            cto1 = ctoc / bignum;
            if (cto1 == ctoc) {
                mul = ctoc;
                done = true;
                cfromc = 1.0;
            } else if (std::fabs(cfrom1) > std::fabs(ctoc) && ctoc != 0.0) {
                mul = smlnum;
                done = false;
                cfromc = cfrom1;
            } else if (std::fabs(cto1) > std::fabs(cfromc)) {
                mul = bignum;
                done = false;
                ctoc = cto1;
            } else {
                mul = ctoc / cfromc;
                done = true;
                if (mul == 1.0) return;
            }
        }
        if (itype == 0) {
            for (blasint j = 1; j <= n; ++j)
                for (blasint i = 1; i <= m; ++i) A_(i, j) = A_(i, j) * mul;
        } else if (itype == 1) {
            for (blasint j = 1; j <= std::min(m, n); ++j)
                for (blasint i = j; i <= m; ++i) A_(i, j) = A_(i, j) * mul;
        } else if (itype == 2) {
            for (blasint j = 1; j <= n; ++j)
                for (blasint i = 1; i <= std::min(j, m); ++i) A_(i, j) = A_(i, j) * mul;
        } else if (itype == 3) {
            for (blasint j = 1; j <= n; ++j)
                for (blasint i = 1; i <= std::min(j + 1, m); ++i) A_(i, j) = A_(i, j) * mul;
        } else if (itype == 4) {
            const blasint k3 = kl + 1, k4 = n + 1;
            for (blasint j = 1; j <= n; ++j)
                for (blasint i = 1; i <= std::min(k3, k4 - j); ++i) A_(i, j) = A_(i, j) * mul;
        } else if (itype == 5) {
            const blasint k1 = ku + 2, k3 = ku + 1;
            for (blasint j = 1; j <= n; ++j)
                for (blasint i = std::max(k1 - j, 1); i <= k3; ++i) A_(i, j) = A_(i, j) * mul;
        } else if (itype == 6) {
            const blasint k1 = kl + ku + 2, k2 = kl + 1, k3 = 2 * kl + ku + 1,
                          k4 = kl + ku + 1 + m;
            for (blasint j = 1; j <= n; ++j)
                for (blasint i = std::max(k1 - j, k2); i <= std::min(k3, k4 - j); ++i)
                    A_(i, j) = A_(i, j) * mul;
        }
    } while (!done);
}

double dlange_m(blasint m, blasint n, const double* a, blasint lda) {
    double value = 0.0;
    if (std::min(m, n) == 0) return value;
    for (blasint j = 1; j <= n; ++j)
        for (blasint i = 1; i <= m; ++i) {
            const double temp = std::fabs(A_(i, j));
            if (value < temp || disnan(temp)) value = temp;
        }
    return value;
}

#undef A_

double dlanst_m(blasint n, const double* d, const double* e) {
    if (n <= 0) return 0.0;
    double anorm = std::fabs(d[n - 1]);
    for (blasint i = 1; i <= n - 1; ++i) {
        double sum = std::fabs(d[i - 1]);
        if (anorm < sum || disnan(sum)) anorm = sum;
        sum = std::fabs(e[i - 1]);
        if (anorm < sum || disnan(sum)) anorm = sum;
    }
    return anorm;
}

}  // namespace lapack
}  // namespace tnx_ob033
