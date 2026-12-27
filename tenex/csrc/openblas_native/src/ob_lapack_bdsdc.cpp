// Bidiagonal divide and conquer of the DGESDD call tree (LAPACK 3.12.0 as
// shipped in OpenBLAS 0.3.34 lapack-netlib): DBDSDC (COMPQ = 'I'), DLASD0,
// DLASDT, DLASD1, DLASD2, DLASD3, DLASD4, DLASD5, DLAED6, DLAMRG, DLASDQ,
// DBDSQR (with vectors), DLASR (pivot 'V'), DLASV2, DLAS2, DLARTG (la_xlartg
// f90 version). Statement-by-statement ports: gfortran evaluates every
// expression left to right without FMA contraction (no vfmadd in any of these
// routines of the library); compile with -ffp-contract=off.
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
// Fortran SIGN(a, b): |a| with the sign bit of b (gfortran uses copysign).
inline double fsign(double a, double b) { return std::copysign(std::fabs(a), b); }
inline double max_of_two(double a, double b) { return std::max(a, b); }
inline double min_of_two(double a, double b) { return std::min(a, b); }
inline double max_of_three(double a, double b, double c) { return std::max(std::max(a, b), c); }
constexpr blasint kSmlsiz = 25;  // ILAENV(9, 'DBDSDC', ...)
}  // namespace

#define AE(arr, ld, i, j) (arr)[((i)-1) + static_cast<blaslong>((j)-1) * (ld)]

// ------------------------------------------------------------------ DLARTG
void dlartg(double f, double g, double* c, double* s, double* r) {
    const double safmin = 0x1p-1022;       // radix**max(minexp-1, 1-maxexp)
    const double safmax = 1.0 / safmin;
    const double rtmin = std::sqrt(safmin);
    const double rtmax = std::sqrt(safmax / 2);
    const double f1 = std::fabs(f);
    const double g1 = std::fabs(g);
    if (g == 0.0) {
        *c = 1.0;
        *s = 0.0;
        *r = f;
    } else if (f == 0.0) {
        *c = 0.0;
        *s = fsign(1.0, g);
        *r = g1;
    } else if (f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax) {
        const double d = std::sqrt(f * f + g * g);
        *c = f1 / d;
        *r = fsign(d, f);
        *s = g / *r;
    } else {
        const double u = min_of_two(safmax, max_of_three(safmin, f1, g1));
        const double fs = f / u;
        const double gs = g / u;
        const double d = std::sqrt(fs * fs + gs * gs);
        *c = std::fabs(fs) / d;
        *r = fsign(d, f);
        *s = gs / *r;
        *r = *r * u;
    }
}

// ------------------------------------------------------------------- DLAS2
void dlas2(double f, double g, double h, double* ssmin, double* ssmax) {
    const double fa = std::fabs(f), ga = std::fabs(g), ha = std::fabs(h);
    const double fhmn = min_of_two(fa, ha);
    const double fhmx = max_of_two(fa, ha);
    if (fhmn == 0.0) {
        *ssmin = 0.0;
        if (fhmx == 0.0) {
            *ssmax = ga;
        } else {
            const double q = min_of_two(fhmx, ga) / max_of_two(fhmx, ga);
            *ssmax = max_of_two(fhmx, ga) * std::sqrt(1.0 + q * q);
        }
    } else {
        if (ga < fhmx) {
            const double as = 1.0 + fhmn / fhmx;
            const double at = (fhmx - fhmn) / fhmx;
            const double q = ga / fhmx;
            const double au = q * q;
            const double c = 2.0 / (std::sqrt(as * as + au) + std::sqrt(at * at + au));
            *ssmin = fhmn * c;
            *ssmax = fhmx / c;
        } else {
            const double au = fhmx / ga;
            if (au == 0.0) {
                *ssmin = (fhmn * fhmx) / ga;
                *ssmax = ga;
            } else {
                const double as = 1.0 + fhmn / fhmx;
                const double at = (fhmx - fhmn) / fhmx;
                const double p1 = as * au, p2 = at * au;
                const double c = 1.0 / (std::sqrt(1.0 + p1 * p1) + std::sqrt(1.0 + p2 * p2));
                *ssmin = (fhmn * c) * au;
                *ssmin = *ssmin + *ssmin;
                *ssmax = ga / (c + c);
            }
        }
    }
}

// ------------------------------------------------------------------ DLASV2
void dlasv2(double f, double g, double h, double* ssmin, double* ssmax, double* snr,
            double* csr, double* snl, double* csl) {
    double ft = f, fa = std::fabs(ft), ht = h, ha = std::fabs(h);
    int pmax = 1;
    const bool swap = (ha > fa);
    if (swap) {
        pmax = 3;
        double temp = ft;
        ft = ht;
        ht = temp;
        temp = fa;
        fa = ha;
        ha = temp;
    }
    const double gt = g, ga = std::fabs(gt);
    double clt, crt, slt, srt;
    if (ga == 0.0) {
        *ssmin = ha;
        *ssmax = fa;
        clt = 1.0;
        crt = 1.0;
        slt = 0.0;
        srt = 0.0;
    } else {
        bool gasmal = true;
        if (ga > fa) {
            pmax = 2;
            if ((fa / ga) < dlamch('E')) {
                gasmal = false;
                *ssmax = ga;
                if (ha > 1.0)
                    *ssmin = fa / (ga / ha);
                else
                    *ssmin = (fa / ga) * ha;
                clt = 1.0;
                slt = ht / gt;
                srt = 1.0;
                crt = ft / gt;
            }
        }
        if (gasmal) {
            const double d = fa - ha;
            double l;
            if (d == fa)
                l = 1.0;
            else
                l = d / fa;
            const double m = gt / ft;
            double t = 2.0 - l;
            const double mm = m * m;
            const double tt = t * t;
            const double s = std::sqrt(tt + mm);
            double r;
            if (l == 0.0)
                r = std::fabs(m);
            else
                r = std::sqrt(l * l + mm);
            const double a = 0.5 * (s + r);
            *ssmin = ha / a;
            *ssmax = fa * a;
            if (mm == 0.0) {
                if (l == 0.0)
                    t = fsign(2.0, ft) * fsign(1.0, gt);
                else
                    t = gt / fsign(d, ft) + m / t;
            } else {
                t = (m / (s + t) + m / (r + l)) * (1.0 + a);
            }
            l = std::sqrt(t * t + 4.0);
            crt = 2.0 / l;
            srt = t / l;
            clt = (crt + srt * m) / a;
            slt = ((ht / ft) * srt) / a;
        }
    }
    if (swap) {
        *csl = srt;
        *snl = crt;
        *csr = slt;
        *snr = clt;
    } else {
        *csl = clt;
        *snl = slt;
        *csr = crt;
        *snr = srt;
    }
    double tsign = 0.0;
    if (pmax == 1) tsign = fsign(1.0, *csr) * fsign(1.0, *csl) * fsign(1.0, f);
    if (pmax == 2) tsign = fsign(1.0, *snr) * fsign(1.0, *csl) * fsign(1.0, g);
    if (pmax == 3) tsign = fsign(1.0, *snr) * fsign(1.0, *snl) * fsign(1.0, h);
    *ssmax = fsign(*ssmax, tsign);
    *ssmin = fsign(*ssmin, tsign * fsign(1.0, f) * fsign(1.0, h));
}

// ------------------------------------------------------------------- DLASR
void dlasr(char side, char pivot, char direct, blasint m, blasint n, const double* c,
           const double* s, double* a, blasint lda) {
#define A(i, j) AE(a, lda, i, j)
    blasint info = 0;
    if (!(lsame(side, 'L') || lsame(side, 'R'))) info = 1;
    else if (!(lsame(pivot, 'V') || lsame(pivot, 'T') || lsame(pivot, 'B'))) info = 2;
    else if (!(lsame(direct, 'F') || lsame(direct, 'B'))) info = 3;
    else if (m < 0) info = 4;
    else if (n < 0) info = 5;
    else if (lda < std::max(1, m)) info = 9;
    if (info != 0) {
        detail::xerbla("DLASR ", info);
        return;
    }
    if (m == 0 || n == 0) return;
    if (!lsame(pivot, 'V')) not_reproduced("DLASR with PIVOT other than 'V'");
    if (lsame(side, 'L')) {
        if (lsame(direct, 'F')) {
            for (blasint j = 1; j <= m - 1; ++j) {
                const double ctemp = c[j - 1], stemp = s[j - 1];
                if (ctemp != 1.0 || stemp != 0.0) {
                    for (blasint i = 1; i <= n; ++i) {
                        const double temp = A(j + 1, i);
                        A(j + 1, i) = ctemp * temp - stemp * A(j, i);
                        A(j, i) = stemp * temp + ctemp * A(j, i);
                    }
                }
            }
        } else {
            for (blasint j = m - 1; j >= 1; --j) {
                const double ctemp = c[j - 1], stemp = s[j - 1];
                if (ctemp != 1.0 || stemp != 0.0) {
                    for (blasint i = 1; i <= n; ++i) {
                        const double temp = A(j + 1, i);
                        A(j + 1, i) = ctemp * temp - stemp * A(j, i);
                        A(j, i) = stemp * temp + ctemp * A(j, i);
                    }
                }
            }
        }
    } else {
        if (lsame(direct, 'F')) {
            for (blasint j = 1; j <= n - 1; ++j) {
                const double ctemp = c[j - 1], stemp = s[j - 1];
                if (ctemp != 1.0 || stemp != 0.0) {
                    for (blasint i = 1; i <= m; ++i) {
                        const double temp = A(i, j + 1);
                        A(i, j + 1) = ctemp * temp - stemp * A(i, j);
                        A(i, j) = stemp * temp + ctemp * A(i, j);
                    }
                }
            }
        } else {
            for (blasint j = n - 1; j >= 1; --j) {
                const double ctemp = c[j - 1], stemp = s[j - 1];
                if (ctemp != 1.0 || stemp != 0.0) {
                    for (blasint i = 1; i <= m; ++i) {
                        const double temp = A(i, j + 1);
                        A(i, j + 1) = ctemp * temp - stemp * A(i, j);
                        A(i, j) = stemp * temp + ctemp * A(i, j);
                    }
                }
            }
        }
    }
#undef A
}

// ------------------------------------------------------------------ DLAMRG
void dlamrg(blasint n1, blasint n2, const double* a, blasint dtrd1, blasint dtrd2,
            blasint* index) {
    blasint n1sv = n1, n2sv = n2;
    blasint ind1 = (dtrd1 > 0) ? 1 : n1;
    blasint ind2 = (dtrd2 > 0) ? 1 + n1 : n1 + n2;
    blasint i = 1;
    while (n1sv > 0 && n2sv > 0) {
        if (a[ind1 - 1] <= a[ind2 - 1]) {
            index[i - 1] = ind1;
            ++i;
            ind1 += dtrd1;
            --n1sv;
        } else {
            index[i - 1] = ind2;
            ++i;
            ind2 += dtrd2;
            --n2sv;
        }
    }
    if (n1sv == 0) {
        for (blasint t = 1; t <= n2sv; ++t) {
            index[i - 1] = ind2;
            ++i;
            ind2 += dtrd2;
        }
    } else {
        for (blasint t = 1; t <= n1sv; ++t) {
            index[i - 1] = ind1;
            ++i;
            ind1 += dtrd1;
        }
    }
}

// ------------------------------------------------------------------ DLASDT
void dlasdt(blasint n, blasint* lvl, blasint* nd, blasint* inode, blasint* ndiml,
            blasint* ndimr, blasint msub) {
    const blasint maxn = std::max(1, n);
    const double temp =
        std::log(static_cast<double>(maxn) / static_cast<double>(msub + 1)) / std::log(2.0);
    *lvl = static_cast<blasint>(temp) + 1;
    blasint i = n / 2;
    inode[0] = i + 1;
    ndiml[0] = i;
    ndimr[0] = n - i - 1;
    blasint il = 0, ir = 1, llst = 1;
    for (blasint nlvl = 1; nlvl <= *lvl - 1; ++nlvl) {
        for (i = 0; i <= llst - 1; ++i) {
            il += 2;
            ir += 2;
            const blasint ncrnt = llst + i;
            ndiml[il - 1] = ndiml[ncrnt - 1] / 2;
            ndimr[il - 1] = ndiml[ncrnt - 1] - ndiml[il - 1] - 1;
            inode[il - 1] = inode[ncrnt - 1] - ndimr[il - 1] - 1;
            ndiml[ir - 1] = ndimr[ncrnt - 1] / 2;
            ndimr[ir - 1] = ndimr[ncrnt - 1] - ndiml[ir - 1] - 1;
            inode[ir - 1] = inode[ncrnt - 1] + ndiml[ir - 1] + 1;
        }
        llst = llst * 2;
    }
    *nd = llst * 2 - 1;
}

// ------------------------------------------------------------------ DLAED6
void dlaed6(blasint kniter, bool orgati, double rho, const double* d, const double* z,
            double finit, double* tau_out, blasint* info) {
    const blasint maxit = 40;
    double tau;
    *info = 0;
    double lbd, ubd;
    if (orgati) {
        lbd = d[1];
        ubd = d[2];
    } else {
        lbd = d[0];
        ubd = d[1];
    }
    if (finit < 0.0)
        lbd = 0.0;
    else
        ubd = 0.0;
    blasint niter = 1;
    tau = 0.0;
    double a, b, c, temp;
    if (kniter == 2) {
        if (orgati) {
            temp = (d[2] - d[1]) / 2.0;
            c = rho + z[0] / ((d[0] - d[1]) - temp);
            a = c * (d[1] + d[2]) + z[1] + z[2];
            b = c * d[1] * d[2] + z[1] * d[2] + z[2] * d[1];
        } else {
            temp = (d[0] - d[1]) / 2.0;
            c = rho + z[2] / ((d[2] - d[1]) - temp);
            a = c * (d[0] + d[1]) + z[0] + z[1];
            b = c * d[0] * d[1] + z[0] * d[1] + z[1] * d[0];
        }
        temp = max_of_three(std::fabs(a), std::fabs(b), std::fabs(c));
        a = a / temp;
        b = b / temp;
        c = c / temp;
        if (c == 0.0)
            tau = b / a;
        else if (a <= 0.0)
            tau = (a - std::sqrt(std::fabs(a * a - 4.0 * b * c))) / (2.0 * c);
        else
            tau = 2.0 * b / (a + std::sqrt(std::fabs(a * a - 4.0 * b * c)));
        if (tau < lbd || tau > ubd) tau = (lbd + ubd) / 2.0;
        if (d[0] == tau || d[1] == tau || d[2] == tau) {
            tau = 0.0;
        } else {
            temp = finit + tau * z[0] / (d[0] * (d[0] - tau)) + tau * z[1] / (d[1] * (d[1] - tau)) +
                   tau * z[2] / (d[2] * (d[2] - tau));
            if (temp <= 0.0)
                lbd = tau;
            else
                ubd = tau;
            if (std::fabs(finit) <= std::fabs(temp)) tau = 0.0;
        }
    }
    const double eps = dlamch('E');
    const double base = dlamch('B');
    // BASE**INT(LOG(SAFMIN)/LOG(BASE)/THREE) with an integer exponent.
    const int ex = static_cast<int>(std::log(dlamch('S')) / std::log(base) / 3.0);
    double small1 = 1.0;
    {
        double p = base;
        int e = ex < 0 ? -ex : ex;
        double acc = 1.0;
        while (e) {
            if (e & 1) acc *= p;
            p *= p;
            e >>= 1;
        }
        small1 = ex < 0 ? 1.0 / acc : acc;
    }
    const double sminv1 = 1.0 / small1;
    const double small2 = small1 * small1;
    const double sminv2 = sminv1 * sminv1;
    if (orgati)
        temp = min_of_two(std::fabs(d[1] - tau), std::fabs(d[2] - tau));
    else
        temp = min_of_two(std::fabs(d[0] - tau), std::fabs(d[1] - tau));
    bool scale = false;
    double sclfac = 1.0, sclinv = 1.0;
    double dscale[3], zscale[3];
    if (temp <= small1) {
        scale = true;
        if (temp <= small2) {
            sclfac = sminv2;
            sclinv = small2;
        } else {
            sclfac = sminv1;
            sclinv = small1;
        }
        for (int i = 0; i < 3; ++i) {
            dscale[i] = d[i] * sclfac;
            zscale[i] = z[i] * sclfac;
        }
        tau = tau * sclfac;
        lbd = lbd * sclfac;
        ubd = ubd * sclfac;
    } else {
        for (int i = 0; i < 3; ++i) {
            dscale[i] = d[i];
            zscale[i] = z[i];
        }
    }
    double fc = 0.0, df = 0.0, ddf = 0.0;
    for (int i = 0; i < 3; ++i) {
        temp = 1.0 / (dscale[i] - tau);
        const double temp1 = zscale[i] * temp;
        const double temp2 = temp1 * temp;
        const double temp3 = temp2 * temp;
        fc = fc + temp1 / dscale[i];
        df = df + temp2;
        ddf = ddf + temp3;
    }
    double f = finit + tau * fc;
    if (std::fabs(f) <= 0.0) goto done;
    if (f <= 0.0)
        lbd = tau;
    else
        ubd = tau;
    {
        const blasint iter = niter + 1;
        for (niter = iter; niter <= maxit; ++niter) {
            double temp1, temp2;
            if (orgati) {
                temp1 = dscale[1] - tau;
                temp2 = dscale[2] - tau;
            } else {
                temp1 = dscale[0] - tau;
                temp2 = dscale[1] - tau;
            }
            a = (temp1 + temp2) * f - temp1 * temp2 * df;
            b = temp1 * temp2 * f;
            c = f - (temp1 + temp2) * df + temp1 * temp2 * ddf;
            temp = max_of_three(std::fabs(a), std::fabs(b), std::fabs(c));
            a = a / temp;
            b = b / temp;
            c = c / temp;
            double eta;
            if (c == 0.0)
                eta = b / a;
            else if (a <= 0.0)
                eta = (a - std::sqrt(std::fabs(a * a - 4.0 * b * c))) / (2.0 * c);
            else
                eta = 2.0 * b / (a + std::sqrt(std::fabs(a * a - 4.0 * b * c)));
            if (f * eta >= 0.0) eta = -f / df;
            tau = tau + eta;
            if (tau < lbd || tau > ubd) tau = (lbd + ubd) / 2.0;
            fc = 0.0;
            double erretm = 0.0;
            df = 0.0;
            ddf = 0.0;
            for (int i = 0; i < 3; ++i) {
                if ((dscale[i] - tau) != 0.0) {
                    temp = 1.0 / (dscale[i] - tau);
                    const double t1 = zscale[i] * temp;
                    const double t2 = t1 * temp;
                    const double t3 = t2 * temp;
                    const double t4 = t1 / dscale[i];
                    fc = fc + t4;
                    erretm = erretm + std::fabs(t4);
                    df = df + t2;
                    ddf = ddf + t3;
                } else {
                    goto done;
                }
            }
            f = finit + tau * fc;
            erretm = 8.0 * (std::fabs(finit) + std::fabs(tau) * erretm) + std::fabs(tau) * df;
            if ((std::fabs(f) <= 4.0 * eps * erretm) || ((ubd - lbd) <= 4.0 * eps * std::fabs(tau)))
                goto done;
            if (f <= 0.0)
                lbd = tau;
            else
                ubd = tau;
        }
        *info = 1;
    }
done:
    if (scale) tau = tau * sclinv;
    *tau_out = tau;
}

// ------------------------------------------------------------------ DLASD5
void dlasd5(blasint i, const double* d, const double* z, double* delta, double rho,
            double* dsigma, double* work) {
    const double del = d[1] - d[0];
    const double delsq = del * (d[1] + d[0]);
    double b, c, tau;
    if (i == 1) {
        const double w = 1.0 + 4.0 * rho *
                                   (z[1] * z[1] / (d[0] + 3.0 * d[1]) -
                                    z[0] * z[0] / (3.0 * d[0] + d[1])) /
                                   del;
        if (w > 0.0) {
            b = delsq + rho * (z[0] * z[0] + z[1] * z[1]);
            c = rho * z[0] * z[0] * delsq;
            tau = 2.0 * c / (b + std::sqrt(std::fabs(b * b - 4.0 * c)));
            tau = tau / (d[0] + std::sqrt(d[0] * d[0] + tau));
            *dsigma = d[0] + tau;
            delta[0] = -tau;
            delta[1] = del - tau;
            work[0] = 2.0 * d[0] + tau;
            work[1] = (d[0] + tau) + d[1];
        } else {
            b = -delsq + rho * (z[0] * z[0] + z[1] * z[1]);
            c = rho * z[1] * z[1] * delsq;
            if (b > 0.0)
                tau = -2.0 * c / (b + std::sqrt(b * b + 4.0 * c));
            else
                tau = (b - std::sqrt(b * b + 4.0 * c)) / 2.0;
            tau = tau / (d[1] + std::sqrt(std::fabs(d[1] * d[1] + tau)));
            *dsigma = d[1] + tau;
            delta[0] = -(del + tau);
            delta[1] = -tau;
            work[0] = d[0] + tau + d[1];
            work[1] = 2.0 * d[1] + tau;
        }
    } else {
        b = -delsq + rho * (z[0] * z[0] + z[1] * z[1]);
        c = rho * z[1] * z[1] * delsq;
        if (b > 0.0)
            tau = (b + std::sqrt(b * b + 4.0 * c)) / 2.0;
        else
            tau = 2.0 * c / (-b + std::sqrt(b * b + 4.0 * c));
        tau = tau / (d[1] + std::sqrt(d[1] * d[1] + tau));
        *dsigma = d[1] + tau;
        delta[0] = -(del + tau);
        delta[1] = -tau;
        work[0] = d[0] + tau + d[1];
        work[1] = 2.0 * d[1] + tau;
    }
}

// ------------------------------------------------------------------ DLASD4
void dlasd4(blasint n, blasint i, const double* d_, const double* z_, double* delta_, double rho,
            double* sigma, double* work_, blasint* info) {
#define D(k) d_[(k)-1]
#define Z(k) z_[(k)-1]
#define DELTA(k) delta_[(k)-1]
#define WORK(k) work_[(k)-1]
    const blasint maxit = 400;
    *info = 0;
    if (n == 1) {
        *sigma = std::sqrt(D(1) * D(1) + rho * Z(1) * Z(1));
        DELTA(1) = 1.0;
        WORK(1) = 1.0;
        return;
    }
    if (n == 2) {
        dlasd5(i, d_, z_, delta_, rho, sigma, work_);
        return;
    }
    const double eps = dlamch('E');
    const double rhoinv = 1.0 / rho;
    double tau2 = 0.0;
    double a, b, c, delsq, delsq2, dphi, dpsi, dtnsq, dtnsq1, erretm, eta, phi, psi, tau, temp,
        temp1, temp2, w, dw, prew, sglb, sgub, sq2, dtiim, dtiip, dtipsq, dtisq;
    double dd[3], zz[3];
    blasint ii, iim1, iip1, ip1, iter, niter;
    bool orgati, swtch, swtch3, geomavg;
    if (i == n) {
        ii = n - 1;
        niter = 1;
        temp = rho / 2.0;
        temp1 = temp / (D(n) + std::sqrt(D(n) * D(n) + temp));
        for (blasint j = 1; j <= n; ++j) {
            WORK(j) = D(j) + D(n) + temp1;
            DELTA(j) = (D(j) - D(n)) - temp1;
        }
        psi = 0.0;
        for (blasint j = 1; j <= n - 2; ++j) psi = psi + Z(j) * Z(j) / (DELTA(j) * WORK(j));
        c = rhoinv + psi;
        w = c + Z(ii) * Z(ii) / (DELTA(ii) * WORK(ii)) + Z(n) * Z(n) / (DELTA(n) * WORK(n));
        if (w <= 0.0) {
            temp1 = std::sqrt(D(n) * D(n) + rho);
            temp = Z(n - 1) * Z(n - 1) /
                       ((D(n - 1) + temp1) * (D(n) - D(n - 1) + rho / (D(n) + temp1))) +
                   Z(n) * Z(n) / rho;
            if (c <= temp) {
                tau = rho;
            } else {
                delsq = (D(n) - D(n - 1)) * (D(n) + D(n - 1));
                a = -c * delsq + Z(n - 1) * Z(n - 1) + Z(n) * Z(n);
                b = Z(n) * Z(n) * delsq;
                if (a < 0.0)
                    tau2 = 2.0 * b / (std::sqrt(a * a + 4.0 * b * c) - a);
                else
                    tau2 = (a + std::sqrt(a * a + 4.0 * b * c)) / (2.0 * c);
                tau = tau2 / (D(n) + std::sqrt(D(n) * D(n) + tau2));
            }
        } else {
            delsq = (D(n) - D(n - 1)) * (D(n) + D(n - 1));
            a = -c * delsq + Z(n - 1) * Z(n - 1) + Z(n) * Z(n);
            b = Z(n) * Z(n) * delsq;
            if (a < 0.0)
                tau2 = 2.0 * b / (std::sqrt(a * a + 4.0 * b * c) - a);
            else
                tau2 = (a + std::sqrt(a * a + 4.0 * b * c)) / (2.0 * c);
            tau = tau2 / (D(n) + std::sqrt(D(n) * D(n) + tau2));
        }
        *sigma = D(n) + tau;
        for (blasint j = 1; j <= n; ++j) {
            DELTA(j) = (D(j) - D(n)) - tau;
            WORK(j) = D(j) + D(n) + tau;
        }
        dpsi = 0.0;
        psi = 0.0;
        erretm = 0.0;
        for (blasint j = 1; j <= ii; ++j) {
            temp = Z(j) / (DELTA(j) * WORK(j));
            psi = psi + Z(j) * temp;
            dpsi = dpsi + temp * temp;
            erretm = erretm + psi;
        }
        erretm = std::fabs(erretm);
        temp = Z(n) / (DELTA(n) * WORK(n));
        phi = Z(n) * temp;
        dphi = temp * temp;
        erretm = 8.0 * (-phi - psi) + erretm - phi + rhoinv;
        w = rhoinv + phi + psi;
        if (std::fabs(w) <= eps * erretm) goto done;
        ++niter;
        dtnsq1 = WORK(n - 1) * DELTA(n - 1);
        dtnsq = WORK(n) * DELTA(n);
        c = w - dtnsq1 * dpsi - dtnsq * dphi;
        a = (dtnsq + dtnsq1) * w - dtnsq * dtnsq1 * (dpsi + dphi);
        b = dtnsq * dtnsq1 * w;
        if (c < 0.0) c = std::fabs(c);
        if (c == 0.0)
            eta = rho - *sigma * *sigma;
        else if (a >= 0.0)
            eta = (a + std::sqrt(std::fabs(a * a - 4.0 * b * c))) / (2.0 * c);
        else
            eta = 2.0 * b / (a - std::sqrt(std::fabs(a * a - 4.0 * b * c)));
        if (w * eta > 0.0) eta = -w / (dpsi + dphi);
        temp = eta - dtnsq;
        if (temp > rho) eta = rho + dtnsq;
        eta = eta / (*sigma + std::sqrt(eta + *sigma * *sigma));
        tau = tau + eta;
        *sigma = *sigma + eta;
        for (blasint j = 1; j <= n; ++j) {
            DELTA(j) = DELTA(j) - eta;
            WORK(j) = WORK(j) + eta;
        }
        dpsi = 0.0;
        psi = 0.0;
        erretm = 0.0;
        for (blasint j = 1; j <= ii; ++j) {
            temp = Z(j) / (WORK(j) * DELTA(j));
            psi = psi + Z(j) * temp;
            dpsi = dpsi + temp * temp;
            erretm = erretm + psi;
        }
        erretm = std::fabs(erretm);
        tau2 = WORK(n) * DELTA(n);
        temp = Z(n) / tau2;
        phi = Z(n) * temp;
        dphi = temp * temp;
        erretm = 8.0 * (-phi - psi) + erretm - phi + rhoinv;
        w = rhoinv + phi + psi;
        iter = niter + 1;
        for (niter = iter; niter <= maxit; ++niter) {
            if (std::fabs(w) <= eps * erretm) goto done;
            dtnsq1 = WORK(n - 1) * DELTA(n - 1);
            dtnsq = WORK(n) * DELTA(n);
            c = w - dtnsq1 * dpsi - dtnsq * dphi;
            a = (dtnsq + dtnsq1) * w - dtnsq1 * dtnsq * (dpsi + dphi);
            b = dtnsq1 * dtnsq * w;
            if (a >= 0.0)
                eta = (a + std::sqrt(std::fabs(a * a - 4.0 * b * c))) / (2.0 * c);
            else
                eta = 2.0 * b / (a - std::sqrt(std::fabs(a * a - 4.0 * b * c)));
            if (w * eta > 0.0) eta = -w / (dpsi + dphi);
            temp = eta - dtnsq;
            if (temp <= 0.0) eta = eta / 2.0;
            eta = eta / (*sigma + std::sqrt(eta + *sigma * *sigma));
            tau = tau + eta;
            *sigma = *sigma + eta;
            for (blasint j = 1; j <= n; ++j) {
                DELTA(j) = DELTA(j) - eta;
                WORK(j) = WORK(j) + eta;
            }
            dpsi = 0.0;
            psi = 0.0;
            erretm = 0.0;
            for (blasint j = 1; j <= ii; ++j) {
                temp = Z(j) / (WORK(j) * DELTA(j));
                psi = psi + Z(j) * temp;
                dpsi = dpsi + temp * temp;
                erretm = erretm + psi;
            }
            erretm = std::fabs(erretm);
            tau2 = WORK(n) * DELTA(n);
            temp = Z(n) / tau2;
            phi = Z(n) * temp;
            dphi = temp * temp;
            erretm = 8.0 * (-phi - psi) + erretm - phi + rhoinv;
            w = rhoinv + phi + psi;
        }
        *info = 1;
        goto done;
    } else {
        niter = 1;
        ip1 = i + 1;
        delsq = (D(ip1) - D(i)) * (D(ip1) + D(i));
        delsq2 = delsq / 2.0;
        sq2 = std::sqrt((D(i) * D(i) + D(ip1) * D(ip1)) / 2.0);
        temp = delsq2 / (D(i) + sq2);
        for (blasint j = 1; j <= n; ++j) {
            WORK(j) = D(j) + D(i) + temp;
            DELTA(j) = (D(j) - D(i)) - temp;
        }
        psi = 0.0;
        for (blasint j = 1; j <= i - 1; ++j) psi = psi + Z(j) * Z(j) / (WORK(j) * DELTA(j));
        phi = 0.0;
        for (blasint j = n; j >= i + 2; --j) phi = phi + Z(j) * Z(j) / (WORK(j) * DELTA(j));
        c = rhoinv + psi + phi;
        w = c + Z(i) * Z(i) / (WORK(i) * DELTA(i)) + Z(ip1) * Z(ip1) / (WORK(ip1) * DELTA(ip1));
        geomavg = false;
        if (w > 0.0) {
            orgati = true;
            ii = i;
            sglb = 0.0;
            sgub = delsq2 / (D(i) + sq2);
            a = c * delsq + Z(i) * Z(i) + Z(ip1) * Z(ip1);
            b = Z(i) * Z(i) * delsq;
            if (a > 0.0)
                tau2 = 2.0 * b / (a + std::sqrt(std::fabs(a * a - 4.0 * b * c)));
            else
                tau2 = (a - std::sqrt(std::fabs(a * a - 4.0 * b * c))) / (2.0 * c);
            tau = tau2 / (D(i) + std::sqrt(D(i) * D(i) + tau2));
            temp = std::sqrt(eps);
            if ((D(i) <= temp * D(ip1)) && (std::fabs(Z(i)) <= temp) && (D(i) > 0.0)) {
                tau = min_of_two(10.0 * D(i), sgub);
                geomavg = true;
            }
        } else {
            orgati = false;
            ii = ip1;
            sglb = -delsq2 / (D(ii) + sq2);
            sgub = 0.0;
            a = c * delsq - Z(i) * Z(i) - Z(ip1) * Z(ip1);
            b = Z(ip1) * Z(ip1) * delsq;
            if (a < 0.0)
                tau2 = 2.0 * b / (a - std::sqrt(std::fabs(a * a + 4.0 * b * c)));
            else
                tau2 = -(a + std::sqrt(std::fabs(a * a + 4.0 * b * c))) / (2.0 * c);
            tau = tau2 / (D(ip1) + std::sqrt(std::fabs(D(ip1) * D(ip1) + tau2)));
        }
        *sigma = D(ii) + tau;
        for (blasint j = 1; j <= n; ++j) {
            WORK(j) = D(j) + D(ii) + tau;
            DELTA(j) = (D(j) - D(ii)) - tau;
        }
        iim1 = ii - 1;
        iip1 = ii + 1;
        dpsi = 0.0;
        psi = 0.0;
        erretm = 0.0;
        for (blasint j = 1; j <= iim1; ++j) {
            temp = Z(j) / (WORK(j) * DELTA(j));
            psi = psi + Z(j) * temp;
            dpsi = dpsi + temp * temp;
            erretm = erretm + psi;
        }
        erretm = std::fabs(erretm);
        dphi = 0.0;
        phi = 0.0;
        for (blasint j = n; j >= iip1; --j) {
            temp = Z(j) / (WORK(j) * DELTA(j));
            phi = phi + Z(j) * temp;
            dphi = dphi + temp * temp;
            erretm = erretm + phi;
        }
        w = rhoinv + phi + psi;
        swtch3 = false;
        if (orgati) {
            if (w < 0.0) swtch3 = true;
        } else {
            if (w > 0.0) swtch3 = true;
        }
        if (ii == 1 || ii == n) swtch3 = false;
        temp = Z(ii) / (WORK(ii) * DELTA(ii));
        dw = dpsi + dphi + temp * temp;
        temp = Z(ii) * temp;
        w = w + temp;
        erretm = 8.0 * (phi - psi) + erretm + 2.0 * rhoinv + 3.0 * std::fabs(temp);
        if (std::fabs(w) <= eps * erretm) goto done;
        if (w <= 0.0)
            sglb = max_of_two(sglb, tau);
        else
            sgub = min_of_two(sgub, tau);
        ++niter;
        // ---- first iteration
        if (!swtch3) {
            dtipsq = WORK(ip1) * DELTA(ip1);
            dtisq = WORK(i) * DELTA(i);
            if (orgati) {
                const double q = Z(i) / dtisq;
                c = w - dtipsq * dw + delsq * (q * q);
            } else {
                const double q = Z(ip1) / dtipsq;
                c = w - dtisq * dw - delsq * (q * q);
            }
            a = (dtipsq + dtisq) * w - dtipsq * dtisq * dw;
            b = dtipsq * dtisq * w;
            if (c == 0.0) {
                if (a == 0.0) {
                    if (orgati)
                        a = Z(i) * Z(i) + dtipsq * dtipsq * (dpsi + dphi);
                    else
                        a = Z(ip1) * Z(ip1) + dtisq * dtisq * (dpsi + dphi);
                }
                eta = b / a;
            } else if (a <= 0.0) {
                eta = (a - std::sqrt(std::fabs(a * a - 4.0 * b * c))) / (2.0 * c);
            } else {
                eta = 2.0 * b / (a + std::sqrt(std::fabs(a * a - 4.0 * b * c)));
            }
        } else {
            dtiim = WORK(iim1) * DELTA(iim1);
            dtiip = WORK(iip1) * DELTA(iip1);
            temp = rhoinv + psi + phi;
            if (orgati) {
                temp1 = Z(iim1) / dtiim;
                temp1 = temp1 * temp1;
                c = (temp - dtiip * (dpsi + dphi)) -
                    (D(iim1) - D(iip1)) * (D(iim1) + D(iip1)) * temp1;
                zz[0] = Z(iim1) * Z(iim1);
                if (dpsi < temp1)
                    zz[2] = dtiip * dtiip * dphi;
                else
                    zz[2] = dtiip * dtiip * ((dpsi - temp1) + dphi);
            } else {
                temp1 = Z(iip1) / dtiip;
                temp1 = temp1 * temp1;
                c = (temp - dtiim * (dpsi + dphi)) -
                    (D(iip1) - D(iim1)) * (D(iim1) + D(iip1)) * temp1;
                if (dphi < temp1)
                    zz[0] = dtiim * dtiim * dpsi;
                else
                    zz[0] = dtiim * dtiim * (dpsi + (dphi - temp1));
                zz[2] = Z(iip1) * Z(iip1);
            }
            zz[1] = Z(ii) * Z(ii);
            dd[0] = dtiim;
            dd[1] = DELTA(ii) * WORK(ii);
            dd[2] = dtiip;
            dlaed6(niter, orgati, c, dd, zz, w, &eta, info);
            if (*info != 0) {
                swtch3 = false;
                *info = 0;
                dtipsq = WORK(ip1) * DELTA(ip1);
                dtisq = WORK(i) * DELTA(i);
                if (orgati) {
                    const double q = Z(i) / dtisq;
                    c = w - dtipsq * dw + delsq * (q * q);
                } else {
                    const double q = Z(ip1) / dtipsq;
                    c = w - dtisq * dw - delsq * (q * q);
                }
                a = (dtipsq + dtisq) * w - dtipsq * dtisq * dw;
                b = dtipsq * dtisq * w;
                if (c == 0.0) {
                    if (a == 0.0) {
                        if (orgati)
                            a = Z(i) * Z(i) + dtipsq * dtipsq * (dpsi + dphi);
                        else
                            a = Z(ip1) * Z(ip1) + dtisq * dtisq * (dpsi + dphi);
                    }
                    eta = b / a;
                } else if (a <= 0.0) {
                    eta = (a - std::sqrt(std::fabs(a * a - 4.0 * b * c))) / (2.0 * c);
                } else {
                    eta = 2.0 * b / (a + std::sqrt(std::fabs(a * a - 4.0 * b * c)));
                }
            }
        }
        if (w * eta >= 0.0) eta = -w / dw;
        eta = eta / (*sigma + std::sqrt(*sigma * *sigma + eta));
        temp = tau + eta;
        if (temp > sgub || temp < sglb) {
            if (w < 0.0)
                eta = (sgub - tau) / 2.0;
            else
                eta = (sglb - tau) / 2.0;
            if (geomavg) {
                if (w < 0.0) {
                    if (tau > 0.0) eta = std::sqrt(sgub * tau) - tau;
                } else {
                    if (sglb > 0.0) eta = std::sqrt(sglb * tau) - tau;
                }
            }
        }
        prew = w;
        tau = tau + eta;
        *sigma = *sigma + eta;
        for (blasint j = 1; j <= n; ++j) {
            WORK(j) = WORK(j) + eta;
            DELTA(j) = DELTA(j) - eta;
        }
        dpsi = 0.0;
        psi = 0.0;
        erretm = 0.0;
        for (blasint j = 1; j <= iim1; ++j) {
            temp = Z(j) / (WORK(j) * DELTA(j));
            psi = psi + Z(j) * temp;
            dpsi = dpsi + temp * temp;
            erretm = erretm + psi;
        }
        erretm = std::fabs(erretm);
        dphi = 0.0;
        phi = 0.0;
        for (blasint j = n; j >= iip1; --j) {
            temp = Z(j) / (WORK(j) * DELTA(j));
            phi = phi + Z(j) * temp;
            dphi = dphi + temp * temp;
            erretm = erretm + phi;
        }
        tau2 = WORK(ii) * DELTA(ii);
        temp = Z(ii) / tau2;
        dw = dpsi + dphi + temp * temp;
        temp = Z(ii) * temp;
        w = rhoinv + phi + psi + temp;
        erretm = 8.0 * (phi - psi) + erretm + 2.0 * rhoinv + 3.0 * std::fabs(temp);
        swtch = false;
        if (orgati) {
            if (-w > std::fabs(prew) / 10.0) swtch = true;
        } else {
            if (w > std::fabs(prew) / 10.0) swtch = true;
        }
        iter = niter + 1;
        for (niter = iter; niter <= maxit; ++niter) {
            if (std::fabs(w) <= eps * erretm) goto done;
            if (w <= 0.0)
                sglb = max_of_two(sglb, tau);
            else
                sgub = min_of_two(sgub, tau);
            if (!swtch3) {
                dtipsq = WORK(ip1) * DELTA(ip1);
                dtisq = WORK(i) * DELTA(i);
                if (!swtch) {
                    if (orgati) {
                        const double q = Z(i) / dtisq;
                        c = w - dtipsq * dw + delsq * (q * q);
                    } else {
                        const double q = Z(ip1) / dtipsq;
                        c = w - dtisq * dw - delsq * (q * q);
                    }
                } else {
                    temp = Z(ii) / (WORK(ii) * DELTA(ii));
                    if (orgati)
                        dpsi = dpsi + temp * temp;
                    else
                        dphi = dphi + temp * temp;
                    c = w - dtisq * dpsi - dtipsq * dphi;
                }
                a = (dtipsq + dtisq) * w - dtipsq * dtisq * dw;
                b = dtipsq * dtisq * w;
                if (c == 0.0) {
                    if (a == 0.0) {
                        if (!swtch) {
                            if (orgati)
                                a = Z(i) * Z(i) + dtipsq * dtipsq * (dpsi + dphi);
                            else
                                a = Z(ip1) * Z(ip1) + dtisq * dtisq * (dpsi + dphi);
                        } else {
                            a = dtisq * dtisq * dpsi + dtipsq * dtipsq * dphi;
                        }
                    }
                    eta = b / a;
                } else if (a <= 0.0) {
                    eta = (a - std::sqrt(std::fabs(a * a - 4.0 * b * c))) / (2.0 * c);
                } else {
                    eta = 2.0 * b / (a + std::sqrt(std::fabs(a * a - 4.0 * b * c)));
                }
            } else {
                dtiim = WORK(iim1) * DELTA(iim1);
                dtiip = WORK(iip1) * DELTA(iip1);
                temp = rhoinv + psi + phi;
                if (swtch) {
                    c = temp - dtiim * dpsi - dtiip * dphi;
                    zz[0] = dtiim * dtiim * dpsi;
                    zz[2] = dtiip * dtiip * dphi;
                } else {
                    if (orgati) {
                        temp1 = Z(iim1) / dtiim;
                        temp1 = temp1 * temp1;
                        temp2 = (D(iim1) - D(iip1)) * (D(iim1) + D(iip1)) * temp1;
                        c = temp - dtiip * (dpsi + dphi) - temp2;
                        zz[0] = Z(iim1) * Z(iim1);
                        if (dpsi < temp1)
                            zz[2] = dtiip * dtiip * dphi;
                        else
                            zz[2] = dtiip * dtiip * ((dpsi - temp1) + dphi);
                    } else {
                        temp1 = Z(iip1) / dtiip;
                        temp1 = temp1 * temp1;
                        temp2 = (D(iip1) - D(iim1)) * (D(iim1) + D(iip1)) * temp1;
                        c = temp - dtiim * (dpsi + dphi) - temp2;
                        if (dphi < temp1)
                            zz[0] = dtiim * dtiim * dpsi;
                        else
                            zz[0] = dtiim * dtiim * (dpsi + (dphi - temp1));
                        zz[2] = Z(iip1) * Z(iip1);
                    }
                }
                dd[0] = dtiim;
                dd[1] = DELTA(ii) * WORK(ii);
                dd[2] = dtiip;
                dlaed6(niter, orgati, c, dd, zz, w, &eta, info);
                if (*info != 0) {
                    swtch3 = false;
                    *info = 0;
                    dtipsq = WORK(ip1) * DELTA(ip1);
                    dtisq = WORK(i) * DELTA(i);
                    if (!swtch) {
                        if (orgati) {
                            const double q = Z(i) / dtisq;
                            c = w - dtipsq * dw + delsq * (q * q);
                        } else {
                            const double q = Z(ip1) / dtipsq;
                            c = w - dtisq * dw - delsq * (q * q);
                        }
                    } else {
                        temp = Z(ii) / (WORK(ii) * DELTA(ii));
                        if (orgati)
                            dpsi = dpsi + temp * temp;
                        else
                            dphi = dphi + temp * temp;
                        c = w - dtisq * dpsi - dtipsq * dphi;
                    }
                    a = (dtipsq + dtisq) * w - dtipsq * dtisq * dw;
                    b = dtipsq * dtisq * w;
                    if (c == 0.0) {
                        if (a == 0.0) {
                            if (!swtch) {
                                if (orgati)
                                    a = Z(i) * Z(i) + dtipsq * dtipsq * (dpsi + dphi);
                                else
                                    a = Z(ip1) * Z(ip1) + dtisq * dtisq * (dpsi + dphi);
                            } else {
                                a = dtisq * dtisq * dpsi + dtipsq * dtipsq * dphi;
                            }
                        }
                        eta = b / a;
                    } else if (a <= 0.0) {
                        eta = (a - std::sqrt(std::fabs(a * a - 4.0 * b * c))) / (2.0 * c);
                    } else {
                        eta = 2.0 * b / (a + std::sqrt(std::fabs(a * a - 4.0 * b * c)));
                    }
                }
            }
            if (w * eta >= 0.0) eta = -w / dw;
            eta = eta / (*sigma + std::sqrt(*sigma * *sigma + eta));
            temp = tau + eta;
            if (temp > sgub || temp < sglb) {
                if (w < 0.0)
                    eta = (sgub - tau) / 2.0;
                else
                    eta = (sglb - tau) / 2.0;
                if (geomavg) {
                    if (w < 0.0) {
                        if (tau > 0.0) eta = std::sqrt(sgub * tau) - tau;
                    } else {
                        if (sglb > 0.0) eta = std::sqrt(sglb * tau) - tau;
                    }
                }
            }
            prew = w;
            tau = tau + eta;
            *sigma = *sigma + eta;
            for (blasint j = 1; j <= n; ++j) {
                WORK(j) = WORK(j) + eta;
                DELTA(j) = DELTA(j) - eta;
            }
            dpsi = 0.0;
            psi = 0.0;
            erretm = 0.0;
            for (blasint j = 1; j <= iim1; ++j) {
                temp = Z(j) / (WORK(j) * DELTA(j));
                psi = psi + Z(j) * temp;
                dpsi = dpsi + temp * temp;
                erretm = erretm + psi;
            }
            erretm = std::fabs(erretm);
            dphi = 0.0;
            phi = 0.0;
            for (blasint j = n; j >= iip1; --j) {
                temp = Z(j) / (WORK(j) * DELTA(j));
                phi = phi + Z(j) * temp;
                dphi = dphi + temp * temp;
                erretm = erretm + phi;
            }
            tau2 = WORK(ii) * DELTA(ii);
            temp = Z(ii) / tau2;
            dw = dpsi + dphi + temp * temp;
            temp = Z(ii) * temp;
            w = rhoinv + phi + psi + temp;
            erretm = 8.0 * (phi - psi) + erretm + 2.0 * rhoinv + 3.0 * std::fabs(temp);
            if (w * prew > 0.0 && std::fabs(w) > std::fabs(prew) / 10.0) swtch = !swtch;
        }
        *info = 1;
    }
done:
    return;
#undef D
#undef Z
#undef DELTA
#undef WORK
}

// ------------------------------------------------------------------ DLASD2
void dlasd2(blasint nl, blasint nr, blasint sqre, blasint* k_out, double* d_, double* z_,
            double alpha, double beta, double* u, blasint ldu, double* vt, blasint ldvt,
            double* dsigma_, double* u2, blasint ldu2, double* vt2, blasint ldvt2,
            blasint* idxp_, blasint* idx_, blasint* idxc_, blasint* idxq_, blasint* coltyp_,
            blasint* info) {
#define D(k) d_[(k)-1]
#define Z(k) z_[(k)-1]
#define DSIGMA(k) dsigma_[(k)-1]
#define IDXP(k) idxp_[(k)-1]
#define IDX(k) idx_[(k)-1]
#define IDXC(k) idxc_[(k)-1]
#define IDXQ(k) idxq_[(k)-1]
#define COLTYP(k) coltyp_[(k)-1]
#define U(i, j) AE(u, ldu, i, j)
#define VT(i, j) AE(vt, ldvt, i, j)
#define U2(i, j) AE(u2, ldu2, i, j)
#define VT2(i, j) AE(vt2, ldvt2, i, j)
    *info = 0;
    if (nl < 1) *info = -1;
    else if (nr < 1) *info = -2;
    else if (sqre != 1 && sqre != 0) *info = -3;
    const blasint n = nl + nr + 1;
    const blasint m = n + sqre;
    if (ldu < n) *info = -10;
    else if (ldvt < m) *info = -12;
    else if (ldu2 < n) *info = -15;
    else if (ldvt2 < m) *info = -17;
    if (*info != 0) {
        detail::xerbla("DLASD2", -*info);
        return;
    }
    const blasint nlp1 = nl + 1, nlp2 = nl + 2;
    const double z1 = alpha * VT(nlp1, nlp1);
    Z(1) = z1;
    for (blasint i = nl; i >= 1; --i) {
        Z(i + 1) = alpha * VT(i, nlp1);
        D(i + 1) = D(i);
        IDXQ(i + 1) = IDXQ(i) + 1;
    }
    for (blasint i = nlp2; i <= m; ++i) Z(i) = beta * VT(i, nlp2);
    for (blasint i = 2; i <= nlp1; ++i) COLTYP(i) = 1;
    for (blasint i = nlp2; i <= n; ++i) COLTYP(i) = 2;
    for (blasint i = nlp2; i <= n; ++i) IDXQ(i) = IDXQ(i) + nlp1;
    for (blasint i = 2; i <= n; ++i) {
        DSIGMA(i) = D(IDXQ(i));
        U2(i, 1) = Z(IDXQ(i));
        IDXC(i) = COLTYP(IDXQ(i));
    }
    dlamrg(nl, nr, &DSIGMA(2), 1, 1, &IDX(2));
    for (blasint i = 2; i <= n; ++i) {
        const blasint idxi = 1 + IDX(i);
        D(i) = DSIGMA(idxi);
        Z(i) = U2(idxi, 1);
        COLTYP(i) = IDXC(idxi);
    }
    const double eps = dlamch('E');
    double tol = max_of_two(std::fabs(alpha), std::fabs(beta));
    // (the deflation tolerance: 8 EPS in the LAPACK copy of OpenBLAS 0.3.33, 64 EPS in that of 0.3.34)
    tol = (detail::cfg().version == 33 ? 8.0 : 8.0 * 8.0) * eps * max_of_two(std::fabs(D(n)), tol);
    blasint k = 1;
    blasint k2 = n + 1;
    blasint jprev = 0, j;
    double c = 1.0, s = 0.0;
    blasint ctot[4], psm[4];
    for (j = 2; j <= n; ++j) {
        if (std::fabs(Z(j)) <= tol) {
            --k2;
            IDXP(k2) = j;
            COLTYP(j) = 4;
            if (j == n) goto label120;
        } else {
            jprev = j;
            goto label90;
        }
    }
label90:
    j = jprev;
    for (;;) {
        ++j;
        if (j > n) break;
        if (std::fabs(Z(j)) <= tol) {
            --k2;
            IDXP(k2) = j;
            COLTYP(j) = 4;
        } else {
            if ((D(j) - D(jprev)) <= tol) {
                s = Z(jprev);
                c = Z(j);
                const double tau = dlapy2(c, s);
                c = c / tau;
                s = -s / tau;
                Z(j) = tau;
                Z(jprev) = 0.0;
                blasint idxjp = IDXQ(IDX(jprev) + 1);
                blasint idxj = IDXQ(IDX(j) + 1);
                if (idxjp <= nlp1) --idxjp;
                if (idxj <= nlp1) --idxj;
                detail::drot_f(n, &U(1, idxjp), 1, &U(1, idxj), 1, c, s);
                detail::drot_f(m, &VT(idxjp, 1), ldvt, &VT(idxj, 1), ldvt, c, s);
                if (COLTYP(j) != COLTYP(jprev)) COLTYP(j) = 3;
                COLTYP(jprev) = 4;
                --k2;
                for (blasint jp = jprev; jp <= j - 1; ++jp) IDXP(k2 + j - 1 - jp) = jp;
                jprev = j;
            } else {
                ++k;
                U2(k, 1) = Z(jprev);
                DSIGMA(k) = D(jprev);
                IDXP(k) = jprev;
                jprev = j;
            }
        }
    }
    // label 110
    ++k;
    U2(k, 1) = Z(jprev);
    DSIGMA(k) = D(jprev);
    IDXP(k) = jprev;
label120:
    for (j = 1; j <= 4; ++j) ctot[j - 1] = 0;
    for (j = 2; j <= n; ++j) {
        const blasint ct = COLTYP(j);
        ctot[ct - 1] = ctot[ct - 1] + 1;
    }
    psm[0] = 2;
    psm[1] = 2 + ctot[0];
    psm[2] = psm[1] + ctot[1];
    psm[3] = psm[2] + ctot[2];
    for (j = 2; j <= n; ++j) {
        const blasint jp = IDXP(j);
        const blasint ct = COLTYP(jp);
        IDXC(psm[ct - 1]) = j;
        psm[ct - 1] = psm[ct - 1] + 1;
    }
    for (j = 2; j <= n; ++j) {
        const blasint jp = IDXP(j);
        DSIGMA(j) = D(jp);
        blasint idxj = IDXQ(IDX(IDXP(IDXC(j))) + 1);
        if (idxj <= nlp1) --idxj;
        detail::dcopy_f(n, &U(1, idxj), 1, &U2(1, j), 1);
        detail::dcopy_f(m, &VT(idxj, 1), ldvt, &VT2(j, 1), ldvt2);
    }
    DSIGMA(1) = 0.0;
    {
        const double hlftol = tol / 2.0;
        if (std::fabs(DSIGMA(2)) <= hlftol) DSIGMA(2) = hlftol;
    }
    if (m > n) {
        Z(1) = dlapy2(z1, Z(m));
        if (Z(1) <= tol) {
            c = 1.0;
            s = 0.0;
            Z(1) = tol;
        } else {
            c = z1 / Z(1);
            s = Z(m) / Z(1);
        }
    } else {
        if (std::fabs(z1) <= tol)
            Z(1) = tol;
        else
            Z(1) = z1;
    }
    detail::dcopy_f(k - 1, &U2(2, 1), 1, &Z(2), 1);
    dlaset('A', n, 1, 0.0, 0.0, u2, ldu2);
    U2(nlp1, 1) = 1.0;
    if (m > n) {
        for (blasint i = 1; i <= nlp1; ++i) {
            VT(m, i) = -s * VT(nlp1, i);
            VT2(1, i) = c * VT(nlp1, i);
        }
        for (blasint i = nlp2; i <= m; ++i) {
            VT2(1, i) = s * VT(m, i);
            VT(m, i) = c * VT(m, i);
        }
    } else {
        detail::dcopy_f(m, &VT(nlp1, 1), ldvt, &VT2(1, 1), ldvt2);
    }
    if (m > n) detail::dcopy_f(m, &VT(m, 1), ldvt, &VT2(m, 1), ldvt2);
    if (n > k) {
        detail::dcopy_f(n - k, &DSIGMA(k + 1), 1, &D(k + 1), 1);
        dlacpy('A', n, n - k, &U2(1, k + 1), ldu2, &U(1, k + 1), ldu);
        dlacpy('A', n - k, m, &VT2(k + 1, 1), ldvt2, &VT(k + 1, 1), ldvt);
    }
    for (j = 1; j <= 4; ++j) COLTYP(j) = ctot[j - 1];
    *k_out = k;
#undef D
#undef Z
#undef DSIGMA
#undef IDXP
#undef IDX
#undef IDXC
#undef IDXQ
#undef COLTYP
#undef U
#undef VT
#undef U2
#undef VT2
}

// ------------------------------------------------------------------ DLASD3
void dlasd3(blasint nl, blasint nr, blasint sqre, blasint k, double* d_, double* q, blasint ldq,
            double* dsigma_, double* u, blasint ldu, double* u2, blasint ldu2, double* vt,
            blasint ldvt, double* vt2, blasint ldvt2, blasint* idxc_, blasint* ctot_, double* z_,
            blasint* info) {
#define D(k_) d_[(k_)-1]
#define Z(k_) z_[(k_)-1]
#define DSIGMA(k_) dsigma_[(k_)-1]
#define IDXC(k_) idxc_[(k_)-1]
#define CTOT(k_) ctot_[(k_)-1]
#define Q(i, j) AE(q, ldq, i, j)
#define U(i, j) AE(u, ldu, i, j)
#define VT(i, j) AE(vt, ldvt, i, j)
#define U2(i, j) AE(u2, ldu2, i, j)
#define VT2(i, j) AE(vt2, ldvt2, i, j)
    *info = 0;
    if (nl < 1) *info = -1;
    else if (nr < 1) *info = -2;
    else if (sqre != 1 && sqre != 0) *info = -3;
    const blasint n = nl + nr + 1;
    const blasint m = n + sqre;
    const blasint nlp1 = nl + 1, nlp2 = nl + 2;
    if (k < 1 || k > n) *info = -4;
    else if (ldq < k) *info = -7;
    else if (ldu < n) *info = -10;
    else if (ldu2 < n) *info = -12;
    else if (ldvt < m) *info = -14;
    else if (ldvt2 < m) *info = -16;
    if (*info != 0) {
        detail::xerbla("DLASD3", -*info);
        return;
    }
    if (k == 1) {
        D(1) = std::fabs(Z(1));
        detail::dcopy_f(m, &VT2(1, 1), ldvt2, &VT(1, 1), ldvt);
        if (Z(1) > 0.0) {
            detail::dcopy_f(n, &U2(1, 1), 1, &U(1, 1), 1);
        } else {
            for (blasint i = 1; i <= n; ++i) U(i, 1) = -U2(i, 1);
        }
        return;
    }
    detail::dcopy_f(k, z_, 1, q, 1);
    double rho = detail::dnrm2_f(k, z_, 1);
    dlascl('G', 0, 0, rho, 1.0, k, 1, z_, k, info);
    rho = rho * rho;
    for (blasint j = 1; j <= k; ++j) {
        dlasd4(k, j, dsigma_, z_, &U(1, j), rho, &D(j), &VT(1, j), info);
        if (*info != 0) return;
    }
    for (blasint i = 1; i <= k; ++i) {
        Z(i) = U(i, k) * VT(i, k);
        for (blasint j = 1; j <= i - 1; ++j)
            Z(i) = Z(i) * (U(i, j) * VT(i, j) / (DSIGMA(i) - DSIGMA(j)) / (DSIGMA(i) + DSIGMA(j)));
        for (blasint j = i; j <= k - 1; ++j)
            Z(i) = Z(i) *
                   (U(i, j) * VT(i, j) / (DSIGMA(i) - DSIGMA(j + 1)) / (DSIGMA(i) + DSIGMA(j + 1)));
        Z(i) = fsign(std::sqrt(std::fabs(Z(i))), Q(i, 1));
    }
    for (blasint i = 1; i <= k; ++i) {
        VT(1, i) = Z(1) / U(1, i) / VT(1, i);
        U(1, i) = -1.0;
        for (blasint j = 2; j <= k; ++j) {
            VT(j, i) = Z(j) / U(j, i) / VT(j, i);
            U(j, i) = DSIGMA(j) * VT(j, i);
        }
        const double temp = detail::dnrm2_f(k, &U(1, i), 1);
        Q(1, i) = U(1, i) / temp;
        for (blasint j = 2; j <= k; ++j) {
            const blasint jc = IDXC(j);
            Q(j, i) = U(jc, i) / temp;
        }
    }
    if (k == 2) {
        dgemm('N', 'N', n, k, k, 1.0, u2, ldu2, q, ldq, 0.0, u, ldu);
    } else {
        if (CTOT(1) > 0) {
            dgemm('N', 'N', nl, k, CTOT(1), 1.0, &U2(1, 2), ldu2, &Q(2, 1), ldq, 0.0, &U(1, 1), ldu);
            if (CTOT(3) > 0) {
                const blasint ktemp = 2 + CTOT(1) + CTOT(2);
                dgemm('N', 'N', nl, k, CTOT(3), 1.0, &U2(1, ktemp), ldu2, &Q(ktemp, 1), ldq, 1.0,
                      &U(1, 1), ldu);
            }
        } else if (CTOT(3) > 0) {
            const blasint ktemp = 2 + CTOT(1) + CTOT(2);
            dgemm('N', 'N', nl, k, CTOT(3), 1.0, &U2(1, ktemp), ldu2, &Q(ktemp, 1), ldq, 0.0,
                  &U(1, 1), ldu);
        } else {
            dlacpy('F', nl, k, u2, ldu2, u, ldu);
        }
        detail::dcopy_f(k, &Q(1, 1), ldq, &U(nlp1, 1), ldu);
        const blasint ktemp = 2 + CTOT(1);
        const blasint ctemp = CTOT(2) + CTOT(3);
        dgemm('N', 'N', nr, k, ctemp, 1.0, &U2(nlp2, ktemp), ldu2, &Q(ktemp, 1), ldq, 0.0,
              &U(nlp2, 1), ldu);
    }
    // label 100
    for (blasint i = 1; i <= k; ++i) {
        const double temp = detail::dnrm2_f(k, &VT(1, i), 1);
        Q(i, 1) = VT(1, i) / temp;
        for (blasint j = 2; j <= k; ++j) {
            const blasint jc = IDXC(j);
            Q(i, j) = VT(jc, i) / temp;
        }
    }
    if (k == 2) {
        dgemm('N', 'N', k, m, k, 1.0, q, ldq, vt2, ldvt2, 0.0, vt, ldvt);
        return;
    }
    blasint ktemp = 1 + CTOT(1);
    dgemm('N', 'N', k, nlp1, ktemp, 1.0, &Q(1, 1), ldq, &VT2(1, 1), ldvt2, 0.0, &VT(1, 1), ldvt);
    ktemp = 2 + CTOT(1) + CTOT(2);
    if (ktemp <= ldvt2)
        dgemm('N', 'N', k, nlp1, CTOT(3), 1.0, &Q(1, ktemp), ldq, &VT2(ktemp, 1), ldvt2, 1.0,
              &VT(1, 1), ldvt);
    ktemp = CTOT(1) + 1;
    const blasint nrp1 = nr + sqre;
    if (ktemp > 1) {
        for (blasint i = 1; i <= k; ++i) Q(i, ktemp) = Q(i, 1);
        for (blasint i = nlp2; i <= m; ++i) VT2(ktemp, i) = VT2(1, i);
    }
    const blasint ctemp = 1 + CTOT(2) + CTOT(3);
    dgemm('N', 'N', k, nrp1, ctemp, 1.0, &Q(1, ktemp), ldq, &VT2(ktemp, nlp2), ldvt2, 0.0,
          &VT(1, nlp2), ldvt);
#undef D
#undef Z
#undef DSIGMA
#undef IDXC
#undef CTOT
#undef Q
#undef U
#undef VT
#undef U2
#undef VT2
}

// ------------------------------------------------------------------ DLASD1
void dlasd1(blasint nl, blasint nr, blasint sqre, double* d, double* alpha, double* beta,
            double* u, blasint ldu, double* vt, blasint ldvt, blasint* idxq, blasint* iwork,
            double* work, blasint* info) {
    *info = 0;
    if (nl < 1) *info = -1;
    else if (nr < 1) *info = -2;
    else if (sqre < 0 || sqre > 1) *info = -3;
    if (*info != 0) {
        detail::xerbla("DLASD1", -*info);
        return;
    }
    const blasint n = nl + nr + 1;
    const blasint m = n + sqre;
    const blasint ldu2 = n, ldvt2 = m;
    const blasint iz = 1, isigma = iz + m, iu2 = isigma + n, ivt2 = iu2 + ldu2 * n,
                  iq = ivt2 + ldvt2 * m;
    const blasint idx = 1, idxc = idx + n, coltyp = idxc + n, idxp = coltyp + n;
    double orgnrm = max_of_two(std::fabs(*alpha), std::fabs(*beta));
    d[nl] = 0.0;  // D(NL+1)
    for (blasint i = 1; i <= n; ++i)
        if (std::fabs(d[i - 1]) > orgnrm) orgnrm = std::fabs(d[i - 1]);
    dlascl('G', 0, 0, orgnrm, 1.0, n, 1, d, n, info);
    *alpha = *alpha / orgnrm;
    *beta = *beta / orgnrm;
    blasint k;
    dlasd2(nl, nr, sqre, &k, d, &work[iz - 1], *alpha, *beta, u, ldu, vt, ldvt,
           &work[isigma - 1], &work[iu2 - 1], ldu2, &work[ivt2 - 1], ldvt2, &iwork[idxp - 1],
           &iwork[idx - 1], &iwork[idxc - 1], idxq, &iwork[coltyp - 1], info);
    const blasint ldq = k;
    dlasd3(nl, nr, sqre, k, d, &work[iq - 1], ldq, &work[isigma - 1], u, ldu, &work[iu2 - 1],
           ldu2, vt, ldvt, &work[ivt2 - 1], ldvt2, &iwork[idxc - 1], &iwork[coltyp - 1],
           &work[iz - 1], info);
    if (*info != 0) return;
    dlascl('G', 0, 0, 1.0, orgnrm, n, 1, d, n, info);
    const blasint n1 = k, n2 = n - k;
    dlamrg(n1, n2, d, 1, -1, idxq);
}

// ------------------------------------------------------------------ DBDSQR
void dbdsqr(char uplo, blasint n, blasint ncvt, blasint nru, blasint ncc, double* d_, double* e_,
            double* vt, blasint ldvt, double* u, blasint ldu, double* c_, blasint ldc,
            double* work_, blasint* info) {
#define D(k) d_[(k)-1]
#define E(k) e_[(k)-1]
#define WORK(k) work_[(k)-1]
#define VT(i, j) AE(vt, ldvt, i, j)
#define U(i, j) AE(u, ldu, i, j)
#define C(i, j) AE(c_, ldc, i, j)
    const double hndrth = 0.01, ten = 10.0, hndrd = 100.0, meigth = -0.125;
    const blasint maxitr = 6;
    *info = 0;
    const bool lower = lsame(uplo, 'L');
    if (!lsame(uplo, 'U') && !lower) *info = -1;
    else if (n < 0) *info = -2;
    else if (ncvt < 0) *info = -3;
    else if (nru < 0) *info = -4;
    else if (ncc < 0) *info = -5;
    else if ((ncvt == 0 && ldvt < 1) || (ncvt > 0 && ldvt < std::max(1, n))) *info = -9;
    else if (ldu < std::max(1, nru)) *info = -11;
    else if ((ncc == 0 && ldc < 1) || (ncc > 0 && ldc < std::max(1, n))) *info = -13;
    if (*info != 0) {
        detail::xerbla("DBDSQR", -*info);
        return;
    }
    if (n == 0) return;
    blasint nm1 = 0, nm12 = 0, nm13 = 0, idir = 0, maxitdivn = 0, iterdivn = 0, iter = 0,
            oldll = 0, oldm = 0, m = 0, ll = 0;
    double eps = 0, unfl = 0, tolmul, tol = 0, smax, smin = 0, sminoa, mu, thresh = 0;
    double cs, sn, r, abss, abse, sigmn, sigmx, sinr, cosr, sinl, cosl, shift, sll, oldcs, oldsn,
        h, f, g;
    if (n == 1) goto label160;
    {
        const bool rotate = (ncvt > 0) || (nru > 0) || (ncc > 0);
        if (!rotate) not_reproduced("DBDSQR without vectors (DLASQ1)");
    }
    nm1 = n - 1;
    nm12 = nm1 + nm1;
    nm13 = nm12 + nm1;
    idir = 0;
    eps = dlamch('E');
    unfl = dlamch('S');
    if (lower) {
        for (blasint i = 1; i <= n - 1; ++i) {
            dlartg(D(i), E(i), &cs, &sn, &r);
            D(i) = r;
            E(i) = sn * D(i + 1);
            D(i + 1) = cs * D(i + 1);
            WORK(i) = cs;
            WORK(nm1 + i) = sn;
        }
        if (nru > 0) dlasr('R', 'V', 'F', nru, n, &WORK(1), &WORK(n), u, ldu);
        if (ncc > 0) dlasr('L', 'V', 'F', n, ncc, &WORK(1), &WORK(n), c_, ldc);
    }
    tolmul = max_of_two(ten, min_of_two(hndrd, std::pow(eps, meigth)));
    tol = tolmul * eps;
    smax = 0.0;
    for (blasint i = 1; i <= n; ++i) smax = max_of_two(smax, std::fabs(D(i)));
    for (blasint i = 1; i <= n - 1; ++i) smax = max_of_two(smax, std::fabs(E(i)));
    smin = 0.0;
    if (tol >= 0.0) {
        sminoa = std::fabs(D(1));
        if (sminoa != 0.0) {
            mu = sminoa;
            for (blasint i = 2; i <= n; ++i) {
                mu = std::fabs(D(i)) * (mu / (mu + std::fabs(E(i - 1))));
                sminoa = min_of_two(sminoa, mu);
                if (sminoa == 0.0) break;
            }
        }
        sminoa = sminoa / std::sqrt(static_cast<double>(n));
        thresh = max_of_two(tol * sminoa,
                            static_cast<double>(maxitr) *
                           (static_cast<double>(n) * (static_cast<double>(n) * unfl)));
    } else {
        thresh = max_of_two(std::fabs(tol) * smax,
                            static_cast<double>(maxitr) *
                           (static_cast<double>(n) * (static_cast<double>(n) * unfl)));
    }
    maxitdivn = maxitr * n;
    iterdivn = 0;
    iter = -1;
    oldll = -1;
    oldm = -1;
    m = n;
label60:
    if (m <= 1) goto label160;
    if (iter >= n) {
        iter = iter - n;
        ++iterdivn;
        if (iterdivn >= maxitdivn) goto label200;
    }
    if (tol < 0.0 && std::fabs(D(m)) <= thresh) D(m) = 0.0;
    smax = std::fabs(D(m));
    {
        bool found = false;
        for (blasint lll = 1; lll <= m - 1; ++lll) {
            ll = m - lll;
            abss = std::fabs(D(ll));
            abse = std::fabs(E(ll));
            if (tol < 0.0 && abss <= thresh) D(ll) = 0.0;
            if (abse <= thresh) {
                found = true;
                break;
            }
            smax = max_of_three(smax, abss, abse);
        }
        if (found) {
            E(ll) = 0.0;
            if (ll == m - 1) {
                m = m - 1;
                goto label60;
            }
        } else {
            ll = 0;
        }
    }
    // label 90
    ll = ll + 1;
    if (ll == m - 1) {
        dlasv2(D(m - 1), E(m - 1), D(m), &sigmn, &sigmx, &sinr, &cosr, &sinl, &cosl);
        D(m - 1) = sigmx;
        E(m - 1) = 0.0;
        D(m) = sigmn;
        if (ncvt > 0) detail::drot_f(ncvt, &VT(m - 1, 1), ldvt, &VT(m, 1), ldvt, cosr, sinr);
        if (nru > 0) detail::drot_f(nru, &U(1, m - 1), 1, &U(1, m), 1, cosl, sinl);
        if (ncc > 0) detail::drot_f(ncc, &C(m - 1, 1), ldc, &C(m, 1), ldc, cosl, sinl);
        m = m - 2;
        goto label60;
    }
    if (ll > oldm || m < oldll) {
        if (std::fabs(D(ll)) >= std::fabs(D(m)))
            idir = 1;
        else
            idir = 2;
    }
    if (idir == 1) {
        if (std::fabs(E(m - 1)) <= std::fabs(tol) * std::fabs(D(m)) ||
            (tol < 0.0 && std::fabs(E(m - 1)) <= thresh)) {
            E(m - 1) = 0.0;
            goto label60;
        }
        if (tol >= 0.0) {
            mu = std::fabs(D(ll));
            smin = mu;
            for (blasint lll = ll; lll <= m - 1; ++lll) {
                if (std::fabs(E(lll)) <= tol * mu) {
                    E(lll) = 0.0;
                    goto label60;
                }
                mu = std::fabs(D(lll + 1)) * (mu / (mu + std::fabs(E(lll))));
                smin = min_of_two(smin, mu);
            }
        }
    } else {
        if (std::fabs(E(ll)) <= std::fabs(tol) * std::fabs(D(ll)) ||
            (tol < 0.0 && std::fabs(E(ll)) <= thresh)) {
            E(ll) = 0.0;
            goto label60;
        }
        if (tol >= 0.0) {
            mu = std::fabs(D(m));
            smin = mu;
            for (blasint lll = m - 1; lll >= ll; --lll) {
                if (std::fabs(E(lll)) <= tol * mu) {
                    E(lll) = 0.0;
                    goto label60;
                }
                mu = std::fabs(D(lll)) * (mu / (mu + std::fabs(E(lll))));
                smin = min_of_two(smin, mu);
            }
        }
    }
    oldll = ll;
    oldm = m;
    if (tol >= 0.0 &&
        static_cast<double>(n) * tol * (smin / smax) <= max_of_two(eps, hndrth * tol)) {
        shift = 0.0;
    } else {
        if (idir == 1) {
            sll = std::fabs(D(ll));
            dlas2(D(m - 1), E(m - 1), D(m), &shift, &r);
        } else {
            sll = std::fabs(D(m));
            dlas2(D(ll), E(ll), D(ll + 1), &shift, &r);
        }
        if (sll > 0.0) {
            const double q = shift / sll;
            if (q * q < eps) shift = 0.0;
        }
    }
    iter = iter + m - ll;
    if (shift == 0.0) {
        if (idir == 1) {
            cs = 1.0;
            oldcs = 1.0;
            oldsn = 0.0;
            for (blasint i = ll; i <= m - 1; ++i) {
                dlartg(D(i) * cs, E(i), &cs, &sn, &r);
                if (i > ll) E(i - 1) = oldsn * r;
                dlartg(oldcs * r, D(i + 1) * sn, &oldcs, &oldsn, &D(i));
                WORK(i - ll + 1) = cs;
                WORK(i - ll + 1 + nm1) = sn;
                WORK(i - ll + 1 + nm12) = oldcs;
                WORK(i - ll + 1 + nm13) = oldsn;
            }
            h = D(m) * cs;
            D(m) = h * oldcs;
            E(m - 1) = h * oldsn;
            if (ncvt > 0) dlasr('L', 'V', 'F', m - ll + 1, ncvt, &WORK(1), &WORK(n), &VT(ll, 1), ldvt);
            if (nru > 0)
                dlasr('R', 'V', 'F', nru, m - ll + 1, &WORK(nm12 + 1), &WORK(nm13 + 1), &U(1, ll),
                      ldu);
            if (ncc > 0)
                dlasr('L', 'V', 'F', m - ll + 1, ncc, &WORK(nm12 + 1), &WORK(nm13 + 1), &C(ll, 1),
                      ldc);
            if (std::fabs(E(m - 1)) <= thresh) E(m - 1) = 0.0;
        } else {
            cs = 1.0;
            oldcs = 1.0;
            oldsn = 0.0;
            for (blasint i = m; i >= ll + 1; --i) {
                dlartg(D(i) * cs, E(i - 1), &cs, &sn, &r);
                if (i < m) E(i) = oldsn * r;
                dlartg(oldcs * r, D(i - 1) * sn, &oldcs, &oldsn, &D(i));
                WORK(i - ll) = cs;
                WORK(i - ll + nm1) = -sn;
                WORK(i - ll + nm12) = oldcs;
                WORK(i - ll + nm13) = -oldsn;
            }
            h = D(ll) * cs;
            D(ll) = h * oldcs;
            E(ll) = h * oldsn;
            if (ncvt > 0)
                dlasr('L', 'V', 'B', m - ll + 1, ncvt, &WORK(nm12 + 1), &WORK(nm13 + 1), &VT(ll, 1),
                      ldvt);
            if (nru > 0) dlasr('R', 'V', 'B', nru, m - ll + 1, &WORK(1), &WORK(n), &U(1, ll), ldu);
            if (ncc > 0) dlasr('L', 'V', 'B', m - ll + 1, ncc, &WORK(1), &WORK(n), &C(ll, 1), ldc);
            if (std::fabs(E(ll)) <= thresh) E(ll) = 0.0;
        }
    } else {
        if (idir == 1) {
            f = (std::fabs(D(ll)) - shift) * (fsign(1.0, D(ll)) + shift / D(ll));
            g = E(ll);
            for (blasint i = ll; i <= m - 1; ++i) {
                dlartg(f, g, &cosr, &sinr, &r);
                if (i > ll) E(i - 1) = r;
                f = cosr * D(i) + sinr * E(i);
                E(i) = cosr * E(i) - sinr * D(i);
                g = sinr * D(i + 1);
                D(i + 1) = cosr * D(i + 1);
                dlartg(f, g, &cosl, &sinl, &r);
                D(i) = r;
                f = cosl * E(i) + sinl * D(i + 1);
                D(i + 1) = cosl * D(i + 1) - sinl * E(i);
                if (i < m - 1) {
                    g = sinl * E(i + 1);
                    E(i + 1) = cosl * E(i + 1);
                }
                WORK(i - ll + 1) = cosr;
                WORK(i - ll + 1 + nm1) = sinr;
                WORK(i - ll + 1 + nm12) = cosl;
                WORK(i - ll + 1 + nm13) = sinl;
            }
            E(m - 1) = f;
            if (ncvt > 0) dlasr('L', 'V', 'F', m - ll + 1, ncvt, &WORK(1), &WORK(n), &VT(ll, 1), ldvt);
            if (nru > 0)
                dlasr('R', 'V', 'F', nru, m - ll + 1, &WORK(nm12 + 1), &WORK(nm13 + 1), &U(1, ll),
                      ldu);
            if (ncc > 0)
                dlasr('L', 'V', 'F', m - ll + 1, ncc, &WORK(nm12 + 1), &WORK(nm13 + 1), &C(ll, 1),
                      ldc);
            if (std::fabs(E(m - 1)) <= thresh) E(m - 1) = 0.0;
        } else {
            f = (std::fabs(D(m)) - shift) * (fsign(1.0, D(m)) + shift / D(m));
            g = E(m - 1);
            for (blasint i = m; i >= ll + 1; --i) {
                dlartg(f, g, &cosr, &sinr, &r);
                if (i < m) E(i) = r;
                f = cosr * D(i) + sinr * E(i - 1);
                E(i - 1) = cosr * E(i - 1) - sinr * D(i);
                g = sinr * D(i - 1);
                D(i - 1) = cosr * D(i - 1);
                dlartg(f, g, &cosl, &sinl, &r);
                D(i) = r;
                f = cosl * E(i - 1) + sinl * D(i - 1);
                D(i - 1) = cosl * D(i - 1) - sinl * E(i - 1);
                if (i > ll + 1) {
                    g = sinl * E(i - 2);
                    E(i - 2) = cosl * E(i - 2);
                }
                WORK(i - ll) = cosr;
                WORK(i - ll + nm1) = -sinr;
                WORK(i - ll + nm12) = cosl;
                WORK(i - ll + nm13) = -sinl;
            }
            E(ll) = f;
            if (std::fabs(E(ll)) <= thresh) E(ll) = 0.0;
            if (ncvt > 0)
                dlasr('L', 'V', 'B', m - ll + 1, ncvt, &WORK(nm12 + 1), &WORK(nm13 + 1), &VT(ll, 1),
                      ldvt);
            if (nru > 0) dlasr('R', 'V', 'B', nru, m - ll + 1, &WORK(1), &WORK(n), &U(1, ll), ldu);
            if (ncc > 0) dlasr('L', 'V', 'B', m - ll + 1, ncc, &WORK(1), &WORK(n), &C(ll, 1), ldc);
        }
    }
    goto label60;
label160:
    for (blasint i = 1; i <= n; ++i) {
        // (0.3.34 turns a negative zero into +0 here; the LAPACK copy of 0.3.33 keeps it)
        if (D(i) == 0.0 && detail::cfg().version != 33) D(i) = 0.0;
        if (D(i) < 0.0) {
            D(i) = -D(i);
            if (ncvt > 0) detail::dscal_f(ncvt, -1.0, &VT(i, 1), ldvt);
        }
    }
    for (blasint i = 1; i <= n - 1; ++i) {
        blasint isub = 1;
        smin = D(1);
        for (blasint j = 2; j <= n + 1 - i; ++j) {
            if (D(j) <= smin) {
                isub = j;
                smin = D(j);
            }
        }
        if (isub != n + 1 - i) {
            D(isub) = D(n + 1 - i);
            D(n + 1 - i) = smin;
            if (ncvt > 0) detail::dswap_f(ncvt, &VT(isub, 1), ldvt, &VT(n + 1 - i, 1), ldvt);
            if (nru > 0) detail::dswap_f(nru, &U(1, isub), 1, &U(1, n + 1 - i), 1);
            if (ncc > 0) detail::dswap_f(ncc, &C(isub, 1), ldc, &C(n + 1 - i, 1), ldc);
        }
    }
    return;
label200:
    *info = 0;
    for (blasint i = 1; i <= n - 1; ++i)
        if (E(i) != 0.0) ++*info;
#undef D
#undef E
#undef WORK
#undef VT
#undef U
#undef C
}

// ------------------------------------------------------------------ DLASDQ
void dlasdq(char uplo, blasint sqre, blasint n, blasint ncvt, blasint nru, blasint ncc,
            double* d_, double* e_, double* vt, blasint ldvt, double* u, blasint ldu, double* c_,
            blasint ldc, double* work_, blasint* info) {
#define D(k) d_[(k)-1]
#define E(k) e_[(k)-1]
#define WORK(k) work_[(k)-1]
#define VT(i, j) AE(vt, ldvt, i, j)
#define U(i, j) AE(u, ldu, i, j)
#define C(i, j) AE(c_, ldc, i, j)
    *info = 0;
    blasint iuplo = 0;
    if (lsame(uplo, 'U')) iuplo = 1;
    if (lsame(uplo, 'L')) iuplo = 2;
    if (iuplo == 0) *info = -1;
    else if (sqre < 0 || sqre > 1) *info = -2;
    else if (n < 0) *info = -3;
    else if (ncvt < 0) *info = -4;
    else if (nru < 0) *info = -5;
    else if (ncc < 0) *info = -6;
    else if ((ncvt == 0 && ldvt < 1) || (ncvt > 0 && ldvt < std::max(1, n))) *info = -10;
    else if (ldu < std::max(1, nru)) *info = -12;
    else if ((ncc == 0 && ldc < 1) || (ncc > 0 && ldc < std::max(1, n))) *info = -14;
    if (*info != 0) {
        detail::xerbla("DLASDQ", -*info);
        return;
    }
    if (n == 0) return;
    const bool rotate = (ncvt > 0) || (nru > 0) || (ncc > 0);
    const blasint np1 = n + 1;
    blasint sqre1 = sqre;
    double cs, sn, r;
    if (iuplo == 1 && sqre1 == 1) {
        for (blasint i = 1; i <= n - 1; ++i) {
            dlartg(D(i), E(i), &cs, &sn, &r);
            D(i) = r;
            E(i) = sn * D(i + 1);
            D(i + 1) = cs * D(i + 1);
            if (rotate) {
                WORK(i) = cs;
                WORK(n + i) = sn;
            }
        }
        dlartg(D(n), E(n), &cs, &sn, &r);
        D(n) = r;
        E(n) = 0.0;
        if (rotate) {
            WORK(n) = cs;
            WORK(n + n) = sn;
        }
        iuplo = 2;
        sqre1 = 0;
        if (ncvt > 0) dlasr('L', 'V', 'F', np1, ncvt, &WORK(1), &WORK(np1), vt, ldvt);
    }
    if (iuplo == 2) {
        for (blasint i = 1; i <= n - 1; ++i) {
            dlartg(D(i), E(i), &cs, &sn, &r);
            D(i) = r;
            E(i) = sn * D(i + 1);
            D(i + 1) = cs * D(i + 1);
            if (rotate) {
                WORK(i) = cs;
                WORK(n + i) = sn;
            }
        }
        if (sqre1 == 1) {
            dlartg(D(n), E(n), &cs, &sn, &r);
            D(n) = r;
            if (rotate) {
                WORK(n) = cs;
                WORK(n + n) = sn;
            }
        }
        if (nru > 0) {
            if (sqre1 == 0)
                dlasr('R', 'V', 'F', nru, n, &WORK(1), &WORK(np1), u, ldu);
            else
                dlasr('R', 'V', 'F', nru, np1, &WORK(1), &WORK(np1), u, ldu);
        }
        if (ncc > 0) {
            if (sqre1 == 0)
                dlasr('L', 'V', 'F', n, ncc, &WORK(1), &WORK(np1), c_, ldc);
            else
                dlasr('L', 'V', 'F', np1, ncc, &WORK(1), &WORK(np1), c_, ldc);
        }
    }
    dbdsqr('U', n, ncvt, nru, ncc, d_, e_, vt, ldvt, u, ldu, c_, ldc, work_, info);
    for (blasint i = 1; i <= n; ++i) {
        blasint isub = i;
        double smin = D(i);
        for (blasint j = i + 1; j <= n; ++j) {
            if (D(j) < smin) {
                isub = j;
                smin = D(j);
            }
        }
        if (isub != i) {
            D(isub) = D(i);
            D(i) = smin;
            if (ncvt > 0) detail::dswap_f(ncvt, &VT(isub, 1), ldvt, &VT(i, 1), ldvt);
            if (nru > 0) detail::dswap_f(nru, &U(1, isub), 1, &U(1, i), 1);
            if (ncc > 0) detail::dswap_f(ncc, &C(isub, 1), ldc, &C(i, 1), ldc);
        }
    }
#undef D
#undef E
#undef WORK
#undef VT
#undef U
#undef C
}

// ------------------------------------------------------------------ DLASD0
void dlasd0(blasint n, blasint sqre, double* d, double* e, double* u, blasint ldu, double* vt,
            blasint ldvt, blasint smlsiz, blasint* iwork, double* work, blasint* info) {
#define U(i, j) AE(u, ldu, i, j)
#define VT(i, j) AE(vt, ldvt, i, j)
#define IWORK(k) iwork[(k)-1]
    *info = 0;
    if (n < 0) *info = -1;
    else if (sqre < 0 || sqre > 1) *info = -2;
    const blasint m = n + sqre;
    if (ldu < n) *info = -6;
    else if (ldvt < m) *info = -8;
    else if (smlsiz < 3) *info = -9;
    if (*info != 0) {
        detail::xerbla("DLASD0", -*info);
        return;
    }
    if (n <= smlsiz) {
        dlasdq('U', sqre, n, m, n, 0, d, e, vt, ldvt, u, ldu, u, ldu, work, info);
        return;
    }
    const blasint inode = 1, ndiml = inode + n, ndimr = ndiml + n, idxq = ndimr + n,
                  iwk = idxq + n;
    blasint nlvl, nd;
    dlasdt(n, &nlvl, &nd, &IWORK(inode), &IWORK(ndiml), &IWORK(ndimr), smlsiz);
    const blasint ndb1 = (nd + 1) / 2;
    const blasint ncc = 0;
    for (blasint i = ndb1; i <= nd; ++i) {
        const blasint i1 = i - 1;
        const blasint ic = IWORK(inode + i1);
        const blasint nl = IWORK(ndiml + i1);
        const blasint nlp1 = nl + 1;
        const blasint nr = IWORK(ndimr + i1);
        const blasint nlf = ic - nl;
        const blasint nrf = ic + 1;
        blasint sqrei = 1;
        dlasdq('U', sqrei, nl, nlp1, nl, ncc, &d[nlf - 1], &e[nlf - 1], &VT(nlf, nlf), ldvt,
               &U(nlf, nlf), ldu, &U(nlf, nlf), ldu, work, info);
        if (*info != 0) return;
        blasint itemp = idxq + nlf - 2;
        for (blasint j = 1; j <= nl; ++j) IWORK(itemp + j) = j;
        if (i == nd)
            sqrei = sqre;
        else
            sqrei = 1;
        const blasint nrp1 = nr + sqrei;
        dlasdq('U', sqrei, nr, nrp1, nr, ncc, &d[nrf - 1], &e[nrf - 1], &VT(nrf, nrf), ldvt,
               &U(nrf, nrf), ldu, &U(nrf, nrf), ldu, work, info);
        if (*info != 0) return;
        itemp = idxq + ic;
        for (blasint j = 1; j <= nr; ++j) IWORK(itemp + j - 1) = j;
    }
    for (blasint lvl = nlvl; lvl >= 1; --lvl) {
        blasint lf, ll;
        if (lvl == 1) {
            lf = 1;
            ll = 1;
        } else {
            lf = 1 << (lvl - 1);
            ll = 2 * lf - 1;
        }
        for (blasint i = lf; i <= ll; ++i) {
            const blasint im1 = i - 1;
            const blasint ic = IWORK(inode + im1);
            const blasint nl = IWORK(ndiml + im1);
            const blasint nr = IWORK(ndimr + im1);
            const blasint nlf = ic - nl;
            blasint sqrei;
            if (sqre == 0 && i == ll)
                sqrei = sqre;
            else
                sqrei = 1;
            const blasint idxqc = idxq + nlf - 1;
            double alpha = d[ic - 1];
            double beta = e[ic - 1];
            dlasd1(nl, nr, sqrei, &d[nlf - 1], &alpha, &beta, &U(nlf, nlf), ldu, &VT(nlf, nlf),
                   ldvt, &IWORK(idxqc), &IWORK(iwk), work, info);
            if (*info != 0) return;
        }
    }
#undef U
#undef VT
#undef IWORK
}

// ------------------------------------------------------------------ DBDSDC
void dbdsdc(char uplo, char compq, blasint n, double* d_, double* e_, double* u, blasint ldu,
            double* vt, blasint ldvt, double* q, blasint* iq, double* work_, blasint* iwork,
            blasint* info) {
#define D(k) d_[(k)-1]
#define E(k) e_[(k)-1]
#define WORK(k) work_[(k)-1]
#define U(i, j) AE(u, ldu, i, j)
#define VT(i, j) AE(vt, ldvt, i, j)
    (void)q;
    (void)iq;
    *info = 0;
    blasint iuplo = 0;
    if (lsame(uplo, 'U')) iuplo = 1;
    if (lsame(uplo, 'L')) iuplo = 2;
    blasint icompq;
    if (lsame(compq, 'N')) icompq = 0;
    else if (lsame(compq, 'P')) icompq = 1;
    else if (lsame(compq, 'I')) icompq = 2;
    else icompq = -1;
    if (iuplo == 0) *info = -1;
    else if (icompq < 0) *info = -2;
    else if (n < 0) *info = -3;
    else if (ldu < 1 || (icompq == 2 && ldu < n)) *info = -7;
    else if (ldvt < 1 || (icompq == 2 && ldvt < n)) *info = -9;
    if (*info != 0) {
        detail::xerbla("DBDSDC", -*info);
        return;
    }
    if (n == 0) return;
    const blasint smlsiz = kSmlsiz;
    if (icompq != 2) not_reproduced("DBDSDC with COMPQ other than 'I'");
    if (n == 1) {
        U(1, 1) = fsign(1.0, D(1));
        VT(1, 1) = 1.0;
        D(1) = std::fabs(D(1));
        return;
    }
    const blasint nm1 = n - 1;
    blasint wstart = 1;
    double cs, sn, r;
    if (iuplo == 2) {
        wstart = 2 * n - 1;
        for (blasint i = 1; i <= n - 1; ++i) {
            dlartg(D(i), E(i), &cs, &sn, &r);
            D(i) = r;
            E(i) = sn * D(i + 1);
            D(i + 1) = cs * D(i + 1);
            WORK(i) = cs;
            WORK(nm1 + i) = -sn;
        }
    }
    if (n <= smlsiz) {
        dlaset('A', n, n, 0.0, 1.0, u, ldu);
        dlaset('A', n, n, 0.0, 1.0, vt, ldvt);
        dlasdq('U', 0, n, n, n, 0, d_, e_, vt, ldvt, u, ldu, u, ldu, &WORK(wstart), info);
    } else {
        dlaset('A', n, n, 0.0, 1.0, u, ldu);
        dlaset('A', n, n, 0.0, 1.0, vt, ldvt);
        const double orgnrm = dlanst_m(n, d_, e_);
        if (orgnrm == 0.0) return;
        blasint ierr;
        dlascl('G', 0, 0, orgnrm, 1.0, n, 1, d_, n, &ierr);
        dlascl('G', 0, 0, orgnrm, 1.0, nm1, 1, e_, nm1, &ierr);
        const double eps = 0.9 * dlamch('E');
        for (blasint i = 1; i <= n; ++i)
            if (std::fabs(D(i)) < eps) D(i) = fsign(eps, D(i));
        blasint start = 1;
        const blasint sqre = 0;
        for (blasint i = 1; i <= nm1; ++i) {
            if ((std::fabs(E(i)) < eps) || (i == nm1)) {
                blasint nsize;
                if (i < nm1) {
                    nsize = i - start + 1;
                } else if (std::fabs(E(i)) >= eps) {
                    nsize = n - start + 1;
                } else {
                    nsize = i - start + 1;
                    U(n, n) = fsign(1.0, D(n));
                    VT(n, n) = 1.0;
                    D(n) = std::fabs(D(n));
                }
                dlasd0(nsize, sqre, &D(start), &E(start), &U(start, start), ldu, &VT(start, start),
                       ldvt, smlsiz, iwork, &WORK(wstart), info);
                if (*info != 0) return;
                start = i + 1;
            }
        }
        dlascl('G', 0, 0, 1.0, orgnrm, n, 1, d_, n, &ierr);
    }
    // label 40
    for (blasint ii = 2; ii <= n; ++ii) {
        const blasint i = ii - 1;
        blasint kk = i;
        double p = D(i);
        for (blasint j = ii; j <= n; ++j) {
            if (D(j) > p) {
                kk = j;
                p = D(j);
            }
        }
        if (kk != i) {
            D(kk) = D(i);
            D(i) = p;
            detail::dswap_f(n, &U(1, i), 1, &U(1, kk), 1);
            detail::dswap_f(n, &VT(i, 1), ldvt, &VT(kk, 1), ldvt);
        }
    }
    if (iuplo == 2) dlasr('L', 'V', 'B', n, n, &WORK(1), &WORK(n), u, ldu);
#undef D
#undef E
#undef WORK
#undef U
#undef VT
}

#undef AE

}  // namespace lapack
}  // namespace tnx_ob033
