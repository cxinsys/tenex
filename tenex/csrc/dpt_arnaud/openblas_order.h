/* Operation orders of the libscipy_openblas 0.3.31.dev SkylakeX kernels
 * reached by SciPy 1.18.1 Arnaud eigsh with one BLAS thread, re-expressed as
 * host/device C++ (see dense/OPENBLAS-NOTICE.txt). The orders were verified
 * bit for bit against that library; the dgemv 'N' row order is that of
 * dense/restart.h product_row. These functions take an explicit leading
 * dimension instead of a packed copy.
 *
 * Compile with floating-point contraction disabled. Every fused multiply-add
 * below is an explicit fma() call that mirrors a vfmadd instruction.
 */
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define OB_HD __host__ __device__
#else
#define OB_HD
#endif

namespace tnx_dpt {

// dgemv 'N' row value of y = A*x (alpha = 1, beta = 0) for an M x N column
// major A (leading dimension lda). Rows at or after M & ~3 use the m3 tail.
OB_HD inline double ob_gemv_n_row(const double *a, std::int64_t lda, std::int64_t rows,
                                  int cols, const double *x, std::int64_t row) {
    double sum = 0.0;
    if (row >= (rows & ~std::int64_t{3})) {
        for (int col = 0; col < cols; ++col)
            sum = fma(a[row + lda * col], x[col], sum);
        return sum;
    }
    int col = 0;
    for (; col + 4 <= cols; col += 4) {
        double group = a[row + lda * (col + 1)] * x[col + 1];
        group = fma(a[row + lda * col], x[col], group);
        group = fma(a[row + lda * (col + 2)], x[col + 2], group);
        group = fma(a[row + lda * (col + 3)], x[col + 3], group);
        sum = group + sum;
    }
    if (col + 2 <= cols) {
        double group = a[row + lda * (col + 1)] * x[col + 1];
        group = fma(a[row + lda * col], x[col], group);
        sum = group + sum;
        col += 2;
    }
    if (col < cols) sum += a[row + lda * col] * x[col];
    return sum;
}

// dgemv 'N' update y = y - A*x (alpha = -1, beta = 1) for one row.
OB_HD inline double ob_gemv_n_subtract_row(const double *a, std::int64_t lda, std::int64_t rows,
                                           int cols, const double *x, std::int64_t row,
                                           double y) {
    if (row >= (rows & ~std::int64_t{3})) {
        double accumulated = 0.0;
        for (int col = 0; col < cols; ++col)
            accumulated = fma(a[row + lda * col], x[col], accumulated);
        return fma(accumulated, -1.0, y);
    }
    int col = 0;
    for (; col + 4 <= cols; col += 4) {
        double group = a[row + lda * (col + 1)] * x[col + 1];
        group = fma(a[row + lda * col], x[col], group);
        group = fma(a[row + lda * (col + 2)], x[col + 2], group);
        group = fma(a[row + lda * (col + 3)], x[col + 3], group);
        y = fma(group, -1.0, y);
    }
    if (cols - col >= 2) {
        double group = a[row + lda * (col + 1)] * x[col + 1];
        group = fma(a[row + lda * col], x[col], group);
        y = fma(group, -1.0, y);
        col += 2;
    }
    if (col < cols) {
        const double scaled = -x[col];
        const double product = a[row + lda * col] * scaled;
        y = y + product;
    }
    return y;
}

OB_HD inline double ob_reduce_four_lanes(const double *lanes) {
    const double first = lanes[2] + lanes[0];
    const double second = lanes[3] + lanes[1];
    return first + second;
}

// Number of 2048-row blocks in the dgemv 'T' main part and the size of one.
OB_HD inline std::int64_t ob_gemv_t_main_rows(std::int64_t rows) { return rows & ~std::int64_t{3}; }
OB_HD inline std::int64_t ob_gemv_t_blocks(std::int64_t rows) {
    return (ob_gemv_t_main_rows(rows) + 2047) / 2048;
}

// Column group kind of column c among `cols` columns: 4 (4x4 kernel, fused,
// 4 lanes), 2 (4x2 kernel, unfused, 2 lanes) or 1 (4x1 kernel, unfused,
// 4 lanes).
OB_HD inline int ob_gemv_t_group(int cols, int col) {
    const int full = cols & ~3;
    if (col < full) return 4;
    if (cols - full >= 2 && col < full + 2) return 2;
    return 1;
}

// Partial value of one 2048-row block for one column (all lanes reduced).
OB_HD inline double ob_gemv_t_block_value(const double *a, std::int64_t lda, std::int64_t rows,
                                          int cols, const double *x, int col, std::int64_t block) {
    const std::int64_t main_rows = ob_gemv_t_main_rows(rows);
    const std::int64_t begin = block * 2048;
    const std::int64_t size = (main_rows - begin) < 2048 ? (main_rows - begin) : 2048;
    const int group = ob_gemv_t_group(cols, col);
    const double *column = a + lda * col;
    if (group == 4) {
        double lanes[4] = {0.0, 0.0, 0.0, 0.0};
        for (std::int64_t offset = 0; offset < size; ++offset) {
            const std::int64_t row = begin + offset;
            lanes[offset & 3] = fma(column[row], x[row], lanes[offset & 3]);
        }
        return ob_reduce_four_lanes(lanes);
    }
    if (group == 2) {
        double lanes[2] = {0.0, 0.0};
        for (std::int64_t offset = 0; offset < size; ++offset) {
            const std::int64_t row = begin + offset;
            lanes[offset & 1] = lanes[offset & 1] + column[row] * x[row];
        }
        return lanes[0] + lanes[1];
    }
    double lanes[4] = {0.0, 0.0, 0.0, 0.0};
    for (std::int64_t offset = 0; offset < size; ++offset) {
        const std::int64_t row = begin + offset;
        lanes[offset & 3] = lanes[offset & 3] + column[row] * x[row];
    }
    return ob_reduce_four_lanes(lanes);
}

// The m3 tail of dgemv 'T' added to the main part of one column.
OB_HD inline double ob_gemv_t_tail(const double *a, std::int64_t lda, std::int64_t rows,
                                   const double *x, int col, double y) {
    const std::int64_t main_rows = ob_gemv_t_main_rows(rows);
    const std::int64_t remaining = rows - main_rows;
    const double *column = a + lda * col;
    if (remaining == 0) return y;
    if (remaining == 1) return fma(column[main_rows], x[main_rows], y);
    double tail = column[main_rows + 1] * x[main_rows + 1];
    tail = fma(column[main_rows], x[main_rows], tail);
    if (remaining == 3) tail = fma(column[main_rows + 2], x[main_rows + 2], tail);
    return y + tail;
}

// Sequential dgemv 'T' (alpha = 1, beta = 0): y[c] = A(:,c)' x.
OB_HD inline void ob_gemv_t(const double *a, std::int64_t lda, std::int64_t rows, int cols,
                            const double *x, double *y) {
    const std::int64_t blocks = ob_gemv_t_blocks(rows);
    for (int col = 0; col < cols; ++col) {
        double value = 0.0;
        for (std::int64_t block = 0; block < blocks; ++block)
            value = value + ob_gemv_t_block_value(a, lda, rows, cols, x, col, block);
        y[col] = ob_gemv_t_tail(a, lda, rows, x, col, value);
    }
}

}  // namespace tnx_dpt
