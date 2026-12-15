// Slingshot smoothing spline (df = 5).
//
// Symmetric band matrices with three super-diagonals, stored by diagonal:
// band[k * nk + j] holds entry (j, j + k), k = 0..3.
// Banded Cholesky factorization and triangular solves follow the column organization of
// LINPACK DPBFA and DPBSL (Dongarra, Bunch, Moler and Stewart, 1979; netlib, public
// domain); the selected inverse follows Hutchinson and de Hoog (1985).
#pragma once

#include "spline_arith.h"

namespace tnx_traj {
namespace spline {
namespace detail {

// Entry (i, j) of a band, i <= j <= i + 3, both < nk.
TNX_TRAJ_HD double band_get(const double* band, int64_t nk, int64_t i, int64_t j) { return band[(j - i) * nk + i]; }

TNX_TRAJ_HD void band_set(double* band, int64_t nk, int64_t i, int64_t j, double v) { band[(j - i) * nk + i] = v; }

// Upper factor U of A = U^T U. Returns false when a pivot is not positive or not finite
// (the factorization fails).
TNX_TRAJ_HD bool band_cholesky(const double* a, double* u, int64_t nk) {
    for (int64_t q = 0; q < nk; ++q) {
        const int64_t r0 = q >= 3 ? q - 3 : 0;
        double sigma = 0.0;
        for (int64_t r = r0; r < q; ++r) {
            double delta = 0.0;
            for (int64_t k = r0; k < r; ++k) delta = fma_rn(band_get(u, nk, k, r), band_get(u, nk, k, q), delta);
            const double urq = div_rn(sub_rn(band_get(a, nk, r, q), delta), band_get(u, nk, r, r));
            band_set(u, nk, r, q, urq);
            sigma = add_rn(sigma, mul_rn(urq, urq));
        }
        const double pivot = sub_rn(band_get(a, nk, q, q), sigma);
        if (!(pivot > 0.0) || !is_finite(pivot)) return false;
        band_set(u, nk, q, q, sqrt_rn(pivot));
    }
    return true;
}

// Entry (i, j) of the selected inverse, symmetric, +0 outside the matrix.
TNX_TRAJ_HD double sym_get(const double* s, int64_t nk, int64_t i, int64_t j) {
    if (i > j) {
        int64_t t = i;
        i = j;
        j = t;
    }
    if (j >= nk) return 0.0;
    return s[(j - i) * nk + i];
}

// Band part (k = 0..3) of the inverse of U^T U.
TNX_TRAJ_HD void band_selected_inverse(const double* u, double* s, int64_t nk) {
    for (int64_t j = nk - 1; j >= 0; --j) {
        const double rho = div_rn(1.0, band_get(u, nk, j, j));
        const double f3 = (j + 3 < nk) ? mul_rn(band_get(u, nk, j, j + 3), rho) : 0.0;
        const double f2 = (j + 2 < nk) ? mul_rn(band_get(u, nk, j, j + 2), rho) : 0.0;
        const double f1 = (j + 1 < nk) ? mul_rn(band_get(u, nk, j, j + 1), rho) : 0.0;
        if (j + 3 < nk) {
            double sum = add_rn(add_rn(mul_rn(f3, sym_get(s, nk, j + 3, j + 3)), mul_rn(f2, sym_get(s, nk, j + 2, j + 3))),
                                mul_rn(f1, sym_get(s, nk, j + 1, j + 3)));
            s[3 * nk + j] = sub_rn(0.0, sum);
        }
        if (j + 2 < nk) {
            double sum = add_rn(add_rn(mul_rn(f3, sym_get(s, nk, j + 2, j + 3)), mul_rn(f2, sym_get(s, nk, j + 2, j + 2))),
                                mul_rn(f1, sym_get(s, nk, j + 1, j + 2)));
            s[2 * nk + j] = sub_rn(0.0, sum);
        }
        if (j + 1 < nk) {
            double sum = add_rn(add_rn(mul_rn(f3, sym_get(s, nk, j + 1, j + 3)), mul_rn(f2, sym_get(s, nk, j + 1, j + 2))),
                                mul_rn(f1, sym_get(s, nk, j + 1, j + 1)));
            s[1 * nk + j] = sub_rn(0.0, sum);
        }
        double d = mul_rn(rho, rho);
        if (j + 3 < nk) {
            d = add_rn(d, mul_rn(mul_rn(f3, f3), sym_get(s, nk, j + 3, j + 3)));
            d = add_rn(d, mul_rn(mul_rn(mul_rn(2.0, f3), f2), sym_get(s, nk, j + 2, j + 3)));
            d = add_rn(d, mul_rn(mul_rn(mul_rn(2.0, f3), f1), sym_get(s, nk, j + 1, j + 3)));
        }
        if (j + 2 < nk) {
            d = add_rn(d, mul_rn(mul_rn(f2, f2), sym_get(s, nk, j + 2, j + 2)));
            d = add_rn(d, mul_rn(mul_rn(mul_rn(2.0, f2), f1), sym_get(s, nk, j + 1, j + 2)));
        }
        if (j + 1 < nk) d = add_rn(d, mul_rn(mul_rn(f1, f1), sym_get(s, nk, j + 1, j + 1)));
        s[j] = d;
    }
}

// Leverage b^T S b for basis values b and base index beta (S the selected inverse),
// before the multiplication by the weight.
TNX_TRAJ_HD double leverage_quadratic_form(const double* s, int64_t nk, int64_t beta, const double b[4]) {
    const double s00 = s[beta], s11 = s[beta + 1], s22 = s[beta + 2], s33 = s[beta + 3];
    const double s01 = s[nk + beta], s12 = s[nk + beta + 1], s23 = s[nk + beta + 2];
    const double s02 = s[2 * nk + beta], s13 = s[2 * nk + beta + 1];
    const double s03 = s[3 * nk + beta];
    double v = mul_rn(s00, mul_rn(b[0], b[0]));
    v = add_rn(v, mul_rn(mul_rn(mul_rn(2.0, s01), b[0]), b[1]));
    v = add_rn(v, mul_rn(mul_rn(mul_rn(2.0, s02), b[0]), b[2]));
    v = add_rn(v, mul_rn(mul_rn(mul_rn(2.0, s03), b[0]), b[3]));
    v = add_rn(v, mul_rn(s11, mul_rn(b[1], b[1])));
    v = add_rn(v, mul_rn(mul_rn(mul_rn(2.0, s12), b[1]), b[2]));
    v = add_rn(v, mul_rn(mul_rn(mul_rn(2.0, s13), b[1]), b[3]));
    v = add_rn(v, mul_rn(s22, mul_rn(b[2], b[2])));
    v = add_rn(v, mul_rn(mul_rn(mul_rn(2.0, s23), b[2]), b[3]));
    v = add_rn(v, mul_rn(s33, mul_rn(b[3], b[3])));
    return v;
}

// Solves U^T U z = c in place. z[k * stride], k = 0..nk-1.
TNX_TRAJ_HD void band_solve(const double* u, int64_t nk, double* z, int64_t stride) {
    for (int64_t q = 0; q < nk; ++q) {
        const int64_t r0 = q >= 3 ? q - 3 : 0;
        double delta = 0.0;
        for (int64_t r = r0; r < q; ++r) delta = fma_rn(band_get(u, nk, r, q), z[r * stride], delta);
        z[q * stride] = div_rn(sub_rn(z[q * stride], delta), band_get(u, nk, q, q));
    }
    for (int64_t q = nk - 1; q >= 0; --q) {
        const int64_t r0 = q >= 3 ? q - 3 : 0;
        z[q * stride] = div_rn(z[q * stride], band_get(u, nk, q, q));
        const double mu = -z[q * stride];
        for (int64_t r = r0; r < q; ++r) z[r * stride] = fma_rn(mu, band_get(u, nk, r, q), z[r * stride]);
    }
}

}  // namespace detail
}  // namespace spline
}  // namespace tnx_traj
