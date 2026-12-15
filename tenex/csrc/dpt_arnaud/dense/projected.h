/*
 * Native symmetric tridiagonal QL/QR for DPT.
 * Algorithm references: SciPy 1.18.1 ARNAUD dstqrb and LAPACK 3.12.1
 * DLAEV2, DLARTG, DLASR, DLANST, DLASCL. See NOTICE.txt for licenses.
 * No SciPy, ARPACK or BLAS calls. Compile with contraction disabled.
 * Internal routine of the Arnaud replay (arnaud_state.h), not a public API.
 */
#pragma once
#include <cmath>
#include <cfloat>
#include <climits>

#ifdef __CUDACC__
#define DPT_HD __host__ __device__
#else
#define DPT_HD
#endif

#include "pair_length.h"

namespace tnx_dpt_dense {

DPT_HD inline double larger(double a, double b) { return a > b ? a : b; }
DPT_HD inline double smaller(double a, double b) { return a < b ? a : b; }

DPT_HD inline void rotation(double f, double g, double &c, double &s, double &r) {
    const double small = DBL_MIN;
    const double large = 1.0 / small;
    const double low = sqrt(small), high = sqrt(large / 2.0);
    if (g == 0.0) { c = 1.0; s = 0.0; r = f; return; }
    if (f == 0.0) { c = 0.0; s = copysign(1.0, g); r = fabs(g); return; }
    if (fabs(f) > low && fabs(f) < high && fabs(g) > low && fabs(g) < high) {
        const double d = sqrt(f * f + g * g);
        c = fabs(f) / d;
        r = copysign(d, f);
        s = g / r;
    } else {
        const double scale = smaller(large, larger(small, larger(fabs(f), fabs(g))));
        const double fs = f / scale, gs = g / scale;
        const double d = sqrt(fs * fs + gs * gs);
        c = fabs(fs) / d;
        r = copysign(d, f);
        s = gs / r;
        r = r * scale;
    }
}

DPT_HD inline void eigen2(double a, double b, double d, double &hi, double &lo,
                         double &c, double &s) {
    const double sum = a + d, diff = a - d, adiff = fabs(diff);
    const double twice = b + b, atwice = fabs(twice);
    const double dominant = fabs(a) > fabs(d) ? a : d;
    const double other = fabs(a) > fabs(d) ? d : a;
    double radius;
    if (adiff > atwice) {
        const double t = atwice / adiff;
        radius = adiff * sqrt(1.0 + t * t);
    } else if (adiff < atwice) {
        const double t = adiff / atwice;
        radius = atwice * sqrt(1.0 + t * t);
    } else {
        radius = atwice * sqrt(2.0);
    }
    const int sign1 = sum < 0.0 ? -1 : 1;
    if (sum < 0.0) {
        hi = 0.5 * (sum - radius);
        lo = (dominant / hi) * other - (b / hi) * b;
    } else if (sum > 0.0) {
        hi = 0.5 * (sum + radius);
        lo = (dominant / hi) * other - (b / hi) * b;
    } else {
        hi = 0.5 * radius;
        lo = -0.5 * radius;
    }
    const int sign2 = diff >= 0.0 ? 1 : -1;
    const double cs = diff >= 0.0 ? diff + radius : diff - radius;
    if (fabs(cs) > atwice) {
        const double t = -twice / cs;
        s = 1.0 / sqrt(1.0 + t * t);
        c = t * s;
    } else if (atwice == 0.0) {
        c = 1.0;
        s = 0.0;
    } else {
        const double t = -cs / twice;
        c = 1.0 / sqrt(1.0 + t * t);
        s = t * c;
    }
    if (sign1 == sign2) { const double old = c; c = -s; s = old; }
}

DPT_HD inline void scale_array(int n, double *x, double from, double to) {
    const double small = DBL_MIN, big = 1.0 / small;
    bool done = false;
    while (!done) {
        const double from_small = from * small;
        double factor;
        if (from_small == from) {
            factor = to / from;
            done = true;
        } else {
            const double to_big = to / big;
            if (to_big == to) { factor = to; from = 1.0; done = true; }
            else if (fabs(from_small) > fabs(to) && to != 0.0) {
                factor = small; from = from_small;
            } else if (fabs(to_big) > fabs(from)) {
                factor = big; to = to_big;
            } else { factor = to / from; done = true; }
        }
        for (int i = 0; i < n; ++i) x[i] *= factor;
    }
}

DPT_HD inline double norm_inf(int n, const double *d, const double *e) {
    if (n == 1) return fabs(d[0]);
    double value = larger(fabs(d[0]) + fabs(e[0]), fabs(e[n - 2]) + fabs(d[n - 1]));
    for (int i = 1; i < n - 1; ++i)
        value = larger(value, (fabs(d[i]) + fabs(e[i])) + fabs(e[i - 1]));
    return value;
}

DPT_HD inline void rotate_pair(double &left, double &right, double c, double s) {
    const double old_right = right;
    right = c * old_right - s * left;
    left = s * old_right + c * left;
}

DPT_HD inline int projected(int n, double *d, double *e, double *z, double *work) {
    if (n < 0 || n > INT_MAX / 30) return -1;
    if (n == 0) return 0;
    if (!d || !z || (n > 1 && (!e || !work))) return -2;
    for (int i = 0; i < n; ++i) if (!std::isfinite(d[i])) return -3;
    for (int i = 0; i < n - 1; ++i) if (!std::isfinite(e[i])) return -3;
    if (n == 1) { z[0] = 1.0; return 0; }
    const double eps2 = DBL_EPSILON * DBL_EPSILON;
    const double max_norm = sqrt(1.0 / DBL_MIN) / 3.0;
    const double min_norm = sqrt(DBL_MIN) / eps2;
    for (int i = 0; i < n - 1; ++i) z[i] = 0.0;
    z[n - 1] = 1.0;
    int iterations = 0, begin = 0;
    while (begin < n) {
        if (begin) e[begin - 1] = 0.0;
        int end = begin;
        for (; end < n - 1; ++end) {
            const double off = fabs(e[end]);
            if (off == 0.0) break;
            if (off <= (sqrt(fabs(d[end])) * sqrt(fabs(d[end + 1]))) * DBL_EPSILON) {
                e[end] = 0.0;
                break;
            }
        }
        const int low = begin, high = end;
        begin = end + 1;
        if (low == high) continue;
        const double anorm = norm_inf(high - low + 1, d + low, e + low);
        if (anorm == 0.0) continue;
        const double target = anorm > max_norm ? max_norm : (anorm < min_norm ? min_norm : anorm);
        if (target != anorm) {
            scale_array(high - low + 1, d + low, anorm, target);
            scale_array(high - low, e + low, anorm, target);
        }
        const bool ql = fabs(d[high]) >= fabs(d[low]);
        int current = ql ? low : high;
        const int stop = ql ? high : low, step = ql ? 1 : -1;
        while (ql ? current <= stop : current >= stop) {
            int split = current;
            for (; split != stop; split += step) {
                const int off = ql ? split : split - 1;
                const double test = fabs(e[off]);
                if (test * test <= (eps2 * fabs(d[split])) * fabs(d[split + step]) + DBL_MIN) break;
            }
            if (split != stop) e[ql ? split : split - 1] = 0.0;
            if (split == current) { current += step; continue; }
            if (split == current + step) {
                const int pair = ql ? current : current - 1;
                double hi, lo, c, s;
                eigen2(d[pair], e[pair], d[pair + 1], hi, lo, c, s);
                if (ql) { work[pair] = c; work[n - 1 + pair] = s; }
                rotate_pair(z[pair], z[pair + 1], c, s);
                d[pair] = hi; d[pair + 1] = lo; e[pair] = 0.0;
                current += 2 * step;
                continue;
            }
            if (iterations == 30 * n) break;
            ++iterations;
            const int off_current = ql ? current : current - 1;
            double g = (d[current + step] - d[current]) / (2.0 * e[off_current]);
            double r = pair_length_unit(g);
            g = d[split] - d[current] + e[off_current] / (g + copysign(r, g));
            double s = 1.0, c = 1.0, p = 0.0;
            for (int i = ql ? split - 1 : split; ql ? i >= current : i < current; i -= step) {
                const double f = s * e[i], b = c * e[i];
                rotation(g, f, c, s, r);
                if (ql ? i != split - 1 : i != split) e[ql ? i + 1 : i - 1] = r;
                const int updated = ql ? i + 1 : i;
                const int neighbor = ql ? i : i + 1;
                g = d[updated] - p;
                r = (d[neighbor] - g) * s + (2.0 * c) * b;
                p = s * r;
                d[updated] = g + p;
                g = c * r - b;
                work[i] = c;
                work[n - 1 + i] = ql ? -s : s;
            }
            for (int i = ql ? split - 1 : split; ql ? i >= current : i < current; i -= step) {
                c = work[i]; s = work[n - 1 + i];
                if (c != 1.0 || s != 0.0) rotate_pair(z[i], z[i + 1], c, s);
            }
            d[current] = d[current] - p;
            e[off_current] = g;
        }
        if (target != anorm) {
            scale_array(high - low + 1, d + low, target, anorm);
            scale_array(high - low, e + low, target, anorm);
        }
        if (iterations >= 30 * n) {
            int nonzero = 0;
            for (int i = 0; i < n - 1; ++i) nonzero += e[i] != 0.0;
            return nonzero;
        }
    }
    for (int i = 0; i < n - 1; ++i) {
        int selected = i;
        for (int j = i + 1; j < n; ++j) if (d[j] < d[selected]) selected = j;
        if (selected != i) {
            double tmp = d[selected]; d[selected] = d[i]; d[i] = tmp;
            tmp = z[selected]; z[selected] = z[i]; z[i] = tmp;
        }
    }
    return 0;
}
}  // namespace tnx_dpt_dense
