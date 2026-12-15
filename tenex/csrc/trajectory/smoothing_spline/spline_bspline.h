// Slingshot smoothing spline (df = 5).
//
// Cubic B-spline evaluation on a knot vector t[0 .. nk+3].
// The operation order follows de Boor's published algorithms (A Practical Guide to
// Splines, chapter X; netlib PPPACK routines BSPLVB, BSPLVD and BVALUE, public
// domain), re-expressed here for order 4 with zero-based indices.
#pragma once

#include "spline_arith.h"

namespace tnx_traj {
namespace spline {
namespace detail {

// Span index for Gram and leverage evaluation: 3 if x <= t[3], nk-1 if x >= t[nk],
// otherwise the largest index l with t[l] <= x (within [3, nk-1]).
TNX_TRAJ_HD int64_t span_index(const double* t, int64_t nk, double x) {
    if (x <= t[3]) return 3;
    if (x >= t[nk]) return nk - 1;
    int64_t lo = 3, hi = nk;  // t[lo] <= x < t[hi]
    while (hi - lo > 1) {
        int64_t mid = lo + (hi - lo) / 2;
        if (t[mid] <= x) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Raises the order of the B-spline values at x on span l from o to o + 1 (o = 1, 2, 3).
// b[0..o-1] holds the order-o values on entry and b[0..o] the order-(o+1) values on exit.
// dr[k] = t[l+k+1] - x and dl[k] = x - t[l-k] are stored as they are first needed.
TNX_TRAJ_HD void bspline_raise_order(const double* t, int64_t l, double x, int o, double* b, double* dr,
                                double* dl) {
    dr[o - 1] = sub_rn(t[l + o], x);
    dl[o - 1] = sub_rn(x, t[l + 1 - o]);
    double carry = 0.0;
    for (int q = 0; q < o; ++q) {
        double right = dr[q];
        double left = dl[o - 1 - q];
        double tau = div_rn(b[q], add_rn(right, left));
        b[q] = add_rn(carry, mul_rn(right, tau));
        carry = mul_rn(left, tau);
    }
    b[o] = carry;
}

// Values of the four cubic B-splines B_{l-3} .. B_l at x.
TNX_TRAJ_HD void bspline_values(const double* t, int64_t l, double x, double b[4]) {
    double dr[3], dl[3];
    b[0] = 1.0;
    bspline_raise_order(t, l, x, 1, b, dr, dl);
    bspline_raise_order(t, l, x, 2, b, dr, dl);
    bspline_raise_order(t, l, x, 3, b, dr, dl);
}

// Values, first and second derivatives of B_{l-3} .. B_l at x.
// out[r][0] values, out[r][1] first derivatives, out[r][2] second derivatives.
TNX_TRAJ_HD void bspline_derivatives(const double* t, int64_t l, double x, double out[4][3]) {
    double dr[3], dl[3];
    double b[4] = {1.0, 0.0, 0.0, 0.0};
    for (int r = 0; r < 4; ++r) {
        out[r][0] = 0.0;
        out[r][1] = 0.0;
        out[r][2] = 0.0;
    }
    bspline_raise_order(t, l, x, 1, b, dr, dl);  // order 2
    out[2][2] = b[0];
    out[3][2] = b[1];
    bspline_raise_order(t, l, x, 2, b, dr, dl);  // order 3
    out[1][1] = b[0];
    out[2][1] = b[1];
    out[3][1] = b[2];
    bspline_raise_order(t, l, x, 3, b, dr, dl);  // order 4
    for (int r = 0; r < 4; ++r) out[r][0] = b[r];

    double a[4][4];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) a[r][c] = (r == c) ? 1.0 : 0.0;

    for (int m = 2; m <= 3; ++m) {
        const int kappa = 5 - m;
        const double fk = static_cast<double>(kappa);
        for (int s = 0; s < kappa; ++s) {
            const int row = 3 - s;
            const int64_t p = l - s;
            const double phi = div_rn(fk, sub_rn(t[p + kappa], t[p]));
            for (int c = 0; c <= row; ++c) a[row][c] = mul_rn(sub_rn(a[row][c], a[row - 1][c]), phi);
        }
        for (int c = 0; c < 4; ++c) {
            double sigma = 0.0;
            int r0 = ((c + 1) > m ? (c + 1) : m) - 1;
            for (int r = r0; r < 4; ++r) sigma = add_rn(mul_rn(a[r][c], out[r][m - 1]), sigma);
            out[c][m - 1] = sigma;
        }
    }
}

// Interval index for spline evaluation: nk when xi equals the closed right end
// t[nk] = t[nk+3], otherwise the number of knots <= xi. Returns -1 if the index is
// outside [4, nk].
TNX_TRAJ_HD int64_t evaluation_interval(const double* t, int64_t nk, double xi) {
    int64_t iota;
    if (xi == t[nk] && t[nk] == t[nk + 3]) {
        iota = nk;
    } else {
        int64_t lo = 0, hi = nk + 4;  // count of t[k] <= xi, binary search
        while (lo < hi) {
            int64_t mid = lo + (hi - lo) / 2;
            if (t[mid] <= xi) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        iota = lo;
    }
    if (iota < 4 || iota > nk) return -1;
    return iota;
}

// Value (deriv = 0) or first derivative (deriv = 1) of the spline with coefficients
// coef[k * stride], k = 0..nk-1, at xi, on the interval iota from evaluation_interval.
TNX_TRAJ_HD double spline_evaluate(const double* t, const double* coef, int64_t stride, int64_t iota, double xi,
                              int deriv) {
    double lt[4], rt[4], g[4];
    for (int j = 1; j <= 3; ++j) {
        lt[j] = sub_rn(xi, t[iota - j]);
        rt[j] = sub_rn(t[iota + j - 1], xi);
    }
    for (int q = 0; q < 4; ++q) g[q] = coef[(iota - 4 + q) * stride];
    for (int o = 1; o <= deriv; ++o) {
        const int kappa = 4 - o;
        const double fk = static_cast<double>(kappa);
        int lam = kappa;
        for (int q = 1; q <= kappa; ++q) {
            g[q - 1] = mul_rn(div_rn(sub_rn(g[q], g[q - 1]), add_rn(lt[lam], rt[q])), fk);
            --lam;
        }
    }
    for (int o = deriv + 1; o <= 3; ++o) {
        const int kappa = 4 - o;
        int lam = kappa;
        for (int q = 1; q <= kappa; ++q) {
            g[q - 1] = div_rn(add_rn(mul_rn(g[q], lt[lam]), mul_rn(g[q - 1], rt[q])), add_rn(lt[lam], rt[q]));
            --lam;
        }
    }
    return g[0];
}

}  // namespace detail
}  // namespace spline
}  // namespace tnx_traj
