/* Native implementation of the symmetric implicit restart.
 * References: ARNAUD dsapps, LAPACK DLARTGP, OpenBLAS SkylakeX DROT/DGEMV.
 * See NOTICE.txt and OPENBLAS-NOTICE.txt. No external numerical calls.
 * Compile with contraction disabled except explicit fma operations.
 */
#pragma once
#include "projected.h"
#include <cstddef>

namespace tnx_dpt_dense {

DPT_HD inline void positive_rotation(double f, double g, double &c, double &s, double &r) {
    if (g == 0.0) { c = copysign(1.0, f); s = 0.0; r = fabs(f); return; }
    if (f == 0.0) { c = 0.0; s = copysign(1.0, g); r = fabs(g); return; }
    // DLAMCH(S)=2^-1022 and DLAMCH(E)=2^-53 in binary64 round-to-nearest.
    // trunc(log(S/E)/log(2)/2) is -484, without dataset-specific constants.
    constexpr double lower = 0x1p-484, upper = 0x1p484;
    double scale = larger(fabs(f), fabs(g));
    int rescale = 0;
    if (scale >= upper) {
        do { f *= lower; g *= lower; ++rescale; scale = larger(fabs(f), fabs(g)); }
        while (scale >= upper && rescale < 20);
    } else if (scale <= lower) {
        do { f *= upper; g *= upper; --rescale; scale = larger(fabs(f), fabs(g)); }
        while (scale <= lower);
    }
    r = sqrt(f * f + g * g);
    c = f / r; s = g / r;
    for (int i = 0; i < rescale; ++i) r *= upper;
    for (int i = 0; i > rescale; --i) r *= lower;
}

DPT_HD inline double product_row(const double *matrix, int rows, int columns,
                                 const double *x, int row) {
    double sum = 0.0;
    if (row >= (rows & ~3)) {
        for (int col = 0; col < columns; ++col)
            sum = fma(matrix[row + size_t(rows) * col], x[col], sum);
        return sum;
    }
    int col = 0;
    for (; col + 4 <= columns; col += 4) {
        double group = matrix[row + size_t(rows) * (col + 1)] * x[col + 1];
        group = fma(matrix[row + size_t(rows) * col], x[col], group);
        group = fma(matrix[row + size_t(rows) * (col + 2)], x[col + 2], group);
        group = fma(matrix[row + size_t(rows) * (col + 3)], x[col + 3], group);
        sum = group + sum;
    }
    if (col + 2 <= columns) {
        double group = matrix[row + size_t(rows) * (col + 1)] * x[col + 1];
        group = fma(matrix[row + size_t(rows) * col], x[col], group);
        sum = group + sum;
        col += 2;
    }
    if (col < columns) sum += matrix[row + size_t(rows) * col] * x[col];
    return sum;
}

DPT_HD inline int restart_rotations(int rows, int order, int kept, const double *shifts,
                          double *basis, double *h, double *residual,
                          double *q, double *work) {
    if (rows < order || kept < 1 || order < kept || order > INT_MAX / 4) return -1;
    const int removed = order - kept;
    if (!basis || !h || !residual || !q || !work || (removed && !shifts)) return -2;
    for (int j = 0; j < removed; ++j) if (!std::isfinite(shifts[j])) return -3;
    for (int j = 0; j < 2 * order; ++j) if (!std::isfinite(h[j])) return -3;
    for (size_t j = 0; j < size_t(order) * order; ++j) q[j] = 0.0;
    for (int j = 0; j < order; ++j) q[j + size_t(order) * j] = 1.0;
    if (removed == 0) return 0;
    for (int shift = 0; shift < removed; ++shift) {
        int begin = 0;
        while (begin < order - 1) {
            int end = begin;
            for (; end < order - 1; ++end) {
                const double threshold = DBL_EPSILON * (fabs(h[order + end]) + fabs(h[order + end + 1]));
                if (h[end + 1] <= threshold) { h[end + 1] = 0.0; break; }
            }
            if (begin != end) {
                double f = h[order + begin] - shifts[shift], g = h[begin + 1];
                for (int j = begin; j < end; ++j) {
                    double c, s, r;
                    positive_rotation(f, g, c, s, r);
                    if (j > begin) h[j] = r;
                    const double a = c * h[order + j] + s * h[j + 1];
                    const double b = c * h[j + 1] + s * h[order + j + 1];
                    const double d = c * h[order + j + 1] - s * h[j + 1];
                    const double e = c * h[j + 1] - s * h[order + j];
                    h[order + j] = c * a + s * b;
                    h[order + j + 1] = c * d - s * e;
                    h[j + 1] = c * e + s * d;
                    const int limit = j + shift + 2 < order ? j + shift + 2 : order;
                    for (int row = 0; row < limit; ++row) {
                        double &left = q[row + size_t(order) * j];
                        double &right = q[row + size_t(order) * (j + 1)];
                        const double old = left;
                        left = fma(c, old, s * right);
                        right = fma(c, right, -(s * old));
                    }
                    if (j < end - 1) {
                        f = h[j + 1]; g = s * h[j + 2]; h[j + 2] = c * h[j + 2];
                    }
                }
            }
            if (h[end] < 0.0) {
                h[end] = -h[end];
                for (int row = 0; row < order; ++row) q[row + size_t(order) * end] = -q[row + size_t(order) * end];
            }
            begin = end + 1;
        }
    }
    for (int j = 0; j < order - 1; ++j) {
        const double threshold = DBL_EPSILON * (fabs(h[order + j]) + fabs(h[order + j + 1]));
        if (h[j + 1] <= threshold) h[j + 1] = 0.0;
    }
    return 0;
}

DPT_HD inline void restart_update_row(int row, int rows, int order, int kept,
                                     double *basis, const double *h, double *residual,
                                     const double *q, double *work) {
    const int removed = order - kept;
    if (h[kept] > 0.0)
        work[rows + row] = product_row(basis, rows, order, q + size_t(order) * kept, row);
    for (int j = 0; j < kept; ++j) {
        work[row] = product_row(basis, rows, order - j, q + size_t(order) * (kept - j - 1), row);
        basis[row + size_t(rows) * (order - j - 1)] = work[row];
    }
    for (int j = 0; j < kept; ++j)
        basis[row + size_t(rows) * j] = basis[row + size_t(rows) * (removed + j)];
    if (h[kept] > 0.0)
        basis[row + size_t(rows) * kept] = work[rows + row];
    const double scale = q[order - 1 + size_t(order) * (kept - 1)];
    residual[row] *= scale;
    if (h[kept] > 0.0) residual[row] = fma(h[kept], basis[row + size_t(rows) * kept], residual[row]);
}

DPT_HD inline int restart(int rows, int order, int kept, const double *shifts,
                         double *basis, double *h, double *residual, double *q, double *work) {
    const int status = restart_rotations(rows, order, kept, shifts, basis, h, residual, q, work);
    if (status || kept == order) return status;
    for (int row = 0; row < rows; ++row)
        restart_update_row(row, rows, order, kept, basis, h, residual, q, work);
    return 0;
}
}  // namespace tnx_dpt_dense
