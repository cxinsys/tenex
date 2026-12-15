/* Native port of LAPACK DSTEQR ('I'). See NOTICE.txt for LAPACK
 * attribution and license. This differs from ARNAUD DSTQRB in machine
 * epsilon, block norm, shift norm and full eigenvector accumulation.
 */
#pragma once
#include "projected.h"
#include <cstddef>
namespace tnx_dpt_dense {
DPT_HD inline double scaled_hypot(double x, double y) {
    const double a = fabs(x), b = fabs(y), hi = larger(a, b), lo = smaller(a, b);
    if (lo == 0.0 || hi > DBL_MAX) return hi;
    const double t = lo / hi;
    return hi * sqrt(1.0 + t * t);
}
DPT_HD inline void rotate_columns(int n, double *z, int col, double c, double s) {
    for (int row = 0; row < n; ++row)
        rotate_pair(z[row + size_t(n) * col], z[row + size_t(n) * (col + 1)], c, s);
}
DPT_HD inline int full_projected(int n, double *d, double *e, double *z, double *work) {
    if (n < 0 || n > INT_MAX / 30) return -1;
    if (n == 0) return 0;
    if (!d || !z || (n > 1 && (!e || !work))) return -2;
    for (int i = 0; i < n; ++i) if (!std::isfinite(d[i])) return -3;
    for (int i = 0; i < n - 1; ++i) if (!std::isfinite(e[i])) return -3;
    if (n == 1) { z[0] = 1.0; return 0; }
    const double eps = DBL_EPSILON * 0.5;
    const double eps2 = eps * eps;
    const double max_norm = sqrt(1.0 / DBL_MIN) / 3.0;
    const double min_norm = sqrt(DBL_MIN) / eps2;
    for (int col = 0; col < n; ++col)
        for (int row = 0; row < n; ++row) z[row + size_t(n) * col] = row == col ? 1.0 : 0.0;
    int iterations = 0, begin = 0;
    while (begin < n) {
        if (begin) e[begin - 1] = 0.0;
        int end = begin;
        for (; end < n - 1; ++end) {
            const double off = fabs(e[end]);
            if (off == 0.0) break;
            if (off <= (sqrt(fabs(d[end])) * sqrt(fabs(d[end + 1]))) * eps) {
                e[end] = 0.0;
                break;
            }
        }
        const int low = begin, high = end;
        begin = end + 1;
        if (low == high) continue;
        double anorm = 0.0;
        for (int i = low; i <= high; ++i) anorm = larger(anorm, fabs(d[i]));
        for (int i = low; i < high; ++i) anorm = larger(anorm, fabs(e[i]));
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
                work[pair] = c; work[n - 1 + pair] = s;
                rotate_columns(n, z, pair, c, s);
                d[pair] = hi; d[pair + 1] = lo; e[pair] = 0.0;
                current += 2 * step;
                continue;
            }
            if (iterations == 30 * n) break;
            ++iterations;
            const int off_current = ql ? current : current - 1;
            double g = (d[current + step] - d[current]) / (2.0 * e[off_current]);
            double r = scaled_hypot(g, 1.0);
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
                if (c != 1.0 || s != 0.0) rotate_columns(n, z, i, c, s);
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
            for (int row = 0; row < n; ++row) {
                tmp = z[row + size_t(n) * selected];
                z[row + size_t(n) * selected] = z[row + size_t(n) * i];
                z[row + size_t(n) * i] = tmp;
            }
        }
    }
    return 0;
}
}  // namespace tnx_dpt_dense

