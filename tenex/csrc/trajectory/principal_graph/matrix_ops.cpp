// Reference arithmetic (matrix products, solve, rounding, node count, reductions on
// column-major matrices).
//
// BLAS/LAPACK routines are reached only through the caller's BlasLapack function
// pointers (the reference uses OpenBLAS 0.3.33, BSD-3-Clause).
#include "matrix_ops.h"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

#include "../curve/curve_reductions.h"

namespace tnx_traj::ppt {
namespace {

using tnx_traj::curve::Ext80;
using tnx_traj::curve::ext80_add_m;
using tnx_traj::curve::ext80_to_double;
using tnx_traj::curve::ext80_zero;

bool all_finite(const double* x, int64_t n) {
    for (int64_t i = 0; i < n; ++i)
        if (!std::isfinite(x[i])) return false;
    return true;
}

bool fits_int(int64_t v) { return v >= 0 && v <= static_cast<int64_t>(INT_MAX); }

// Product of the non-negative extents does not overflow the addressable range.
bool size_ok(int64_t a, int64_t b) {
    if (a == 0 || b == 0) return true;
    return a <= static_cast<int64_t>(PTRDIFF_MAX / static_cast<int64_t>(sizeof(double))) / b;
}

bool blas_products_present(const BlasLapack& blas) {
    return blas.dgemm != nullptr && blas.dgemv != nullptr;
}

// Shared argument checks of the three products. a has `a_count` entries, b has c*q.
Status check_product_args(const BlasLapack& blas, const double* a, int64_t a_count,
                          const double* b, int64_t c, int64_t q, double* out,
                          int64_t out_count) {
    if (a_count < 0 || c < 0 || q < 0 || out_count < 0) return Status::invalid_argument;
    if ((a_count > 0 && a == nullptr) || (c * q > 0 && b == nullptr) ||
        (out_count > 0 && out == nullptr))
        return Status::invalid_argument;
    if (!blas_products_present(blas)) return Status::invalid_argument;
    if (!all_finite(a, a_count) || !all_finite(b, c * q)) return Status::unsupported;
    return Status::ok;
}

}  // namespace

// ---------------------------------------------------------------- products

Status matrix_product(const BlasLapack& blas, const double* a, int64_t r, int64_t c,
                      const double* b, int64_t q, double* out) {
    try {
        if (r < 0 || c < 0 || q < 0) return Status::invalid_argument;
        if (!size_ok(r, c) || !size_ok(c, q) || !size_ok(r, q)) return Status::unsupported;
        const Status st = check_product_args(blas, a, r * c, b, c, q, out, r * q);
        if (st != Status::ok) return st;
        if (r == 0 || q == 0) return Status::ok;
        if (c == 0) {
            for (int64_t i = 0; i < r * q; ++i) out[i] = 0.0;
            return Status::ok;
        }
        if (!fits_int(r) || !fits_int(c) || !fits_int(q)) return Status::unsupported;
        const int ri = static_cast<int>(r), ci = static_cast<int>(c), qi = static_cast<int>(q);
        const double one = 1.0, zero = 0.0;
        const int inc = 1;
        if (q == 1) {
            // A (r x c) times the vector B.
            blas.dgemv("N", &ri, &ci, &one, a, &ri, b, &inc, &zero, out, &inc, 1);
        } else if (r == 1) {
            // The vector A times B (c x q): B transposed times A, a 1 x q result.
            blas.dgemv("T", &ci, &qi, &one, b, &ci, a, &inc, &zero, out, &inc, 1);
        } else {
            blas.dgemm("N", "N", &ri, &qi, &ci, &one, a, &ri, b, &ci, &zero, out, &ri, 1, 1);
        }
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

Status transposed_copy_product(const BlasLapack& blas, const double* a, int64_t c, int64_t r,
                               const double* b, int64_t q, double* out) {
    try {
        if (r < 0 || c < 0 || q < 0) return Status::invalid_argument;
        if (!size_ok(r, c)) return Status::unsupported;
        if (r * c > 0 && a == nullptr) return Status::invalid_argument;
        // Explicit transposed copy: A^T is r x c with A^T[i, k] = A[k, i].
        std::vector<double> at(static_cast<size_t>(r * c));
        for (int64_t i = 0; i < r; ++i)
            for (int64_t k = 0; k < c; ++k) at[static_cast<size_t>(i + k * r)] = a[k + i * c];
        return matrix_product(blas, at.data(), r, c, b, q, out);
    } catch (...) {
        return Status::internal_error;
    }
}

Status transposed_product(const BlasLapack& blas, const double* a, int64_t c, int64_t r,
                          const double* b, int64_t q, double* out) {
    try {
        if (r < 0 || c < 0 || q < 0) return Status::invalid_argument;
        if (!size_ok(r, c) || !size_ok(c, q) || !size_ok(r, q)) return Status::unsupported;
        const Status st = check_product_args(blas, a, c * r, b, c, q, out, r * q);
        if (st != Status::ok) return st;
        if (r == 0 || q == 0) return Status::ok;
        if (c == 0) {
            for (int64_t i = 0; i < r * q; ++i) out[i] = 0.0;
            return Status::ok;
        }
        if (!fits_int(r) || !fits_int(c) || !fits_int(q)) return Status::unsupported;
        const int ri = static_cast<int>(r), ci = static_cast<int>(c), qi = static_cast<int>(q);
        const double one = 1.0, zero = 0.0;
        const int inc = 1;
        // A vector operand goes to DGEMV instead of DGEMM "T","N"; for these shapes this
        // choice gives the bits of the reference A^T B with the same BLAS.
        if (q == 1) {
            // A^T (r x c) times the vector B: A transposed times B.
            blas.dgemv("T", &ci, &ri, &one, a, &ci, b, &inc, &zero, out, &inc, 1);
        } else if (r == 1) {
            // The vector A (as 1 x c) times B (c x q): B transposed times A.
            blas.dgemv("T", &ci, &qi, &one, b, &ci, a, &inc, &zero, out, &inc, 1);
        } else {
            blas.dgemm("T", "N", &ri, &qi, &ci, &one, a, &ci, b, &ci, &zero, out, &ri, 1, 1);
        }
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

// ---------------------------------------------------------------- solve

// Matrices from this order on try the zero-skipping solve first.
constexpr int64_t kZeroSkippingMinimum = 256;

Status matrix_inverse(const BlasLapack& blas, const double* q, int64_t K, double* inverse,
                      Diagnostics* diagnostics, int64_t threads) {
    try {
        if (K <= 0 || q == nullptr || inverse == nullptr) return Status::invalid_argument;
        if (blas.dgesv == nullptr || blas.dlange == nullptr || blas.dgecon == nullptr)
            return Status::invalid_argument;
        if (!fits_int(K) || !size_ok(K, K) || !fits_int(4 * K)) return Status::unsupported;
        const int64_t count = K * K;
        if (!all_finite(q, count)) return Status::unsupported;
        const int n = static_cast<int>(K);

        // 1-norm of the original matrix (DLANGE "1" does not use the work array).
        double norm_work = 0.0;
        const double anorm = blas.dlange("1", &n, &n, q, &n, &norm_work, 1);

        std::vector<double> lu(q, q + count);
        // The identity as right-hand side; DGESV overwrites it with the inverse.
        for (int64_t i = 0; i < count; ++i) inverse[i] = 0.0;
        for (int64_t i = 0; i < K; ++i) inverse[i + i * K] = 1.0;
        std::vector<int> pivots(static_cast<size_t>(K));
        int info = 0;
        // The SimplePPT system (a tree Laplacian plus a diagonal) keeps few non-zeros in
        // its LU factors: the provider's dgesv_zero_skipping forms only the products with
        // two non-zero factors. The pivots, info and every non-zero value equal those of
        // DGESV; zeros may differ in sign, which the condition estimate below (magnitudes)
        // and the product B times inverse of the caller (partial sums from +0, to which a
        // signed zero adds +0) cannot see. Past its work limit (a matrix with dense
        // factors) it stops, and DGESV runs on fresh copies.
        bool solved = false;
        if (K >= kZeroSkippingMinimum && blas.dgesv_zero_skipping != nullptr) {
            const int64_t limit = 64 * K * K + 10000000;
            solved = blas.dgesv_zero_skipping(&n, &n, lu.data(), &n, pivots.data(), inverse, &n, &info, limit,
                                              threads);
            if (!solved) {
                std::copy(q, q + count, lu.begin());
                for (int64_t i = 0; i < count; ++i) inverse[i] = 0.0;
                for (int64_t i = 0; i < K; ++i) inverse[i + i * K] = 1.0;
                info = 0;
            }
        }
        if (solved) {
            // done
        } else if (threads > 1 && blas.dgesv_threads != nullptr) {
            blas.dgesv_threads(&n, &n, lu.data(), &n, pivots.data(), inverse, &n, &info, threads);
        } else {
            blas.dgesv(&n, &n, lu.data(), &n, pivots.data(), inverse, &n, &info);
        }
        if (info < 0) return Status::internal_error;
        if (info > 0) {
            if (diagnostics) {
                char text[128];
                std::snprintf(text, sizeof text,
                              "cannot invert the matrix: its LU factorization has a zero pivot in row %d",
                              info);
                diagnostics->message = text;
            }
            return Status::reference_error;
        }
        double rcond = 0.0;
        std::vector<double> work(static_cast<size_t>(4 * K));
        std::vector<int> iwork(static_cast<size_t>(K));
        blas.dgecon("1", &n, lu.data(), &n, &anorm, &rcond, work.data(), iwork.data(), &info, 1);
        if (info < 0) return Status::internal_error;
        if (rcond < DBL_EPSILON) {
            if (diagnostics) {
                char text[160];
                std::snprintf(text, sizeof text,
                              "cannot invert the matrix: its reciprocal condition number %g is below 2^-52",
                              rcond);
                diagnostics->message = text;
            }
            return Status::reference_error;
        }
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

// ---------------------------------------------------------------- node count

int64_t default_node_count(int64_t communities, int64_t cells) {
    // (communities * 15) * log10(cells), left to right in binary64, system log10,
    // then round half to even (the default rounding mode makes nearbyint ties-to-even).
    const double product = static_cast<double>(communities) * 15.0;
    const double value = product * std::log10(static_cast<double>(cells));
    return static_cast<int64_t>(std::nearbyint(value));
}

int64_t resolve_center_count(int64_t communities, int64_t cells, int64_t user_ncenter) {
    const int64_t cap = cells - 1;
    if (user_ncenter == 0) {
        const int64_t value = default_node_count(communities, cells);
        return value >= cells ? cap : value;
    }
    return user_ncenter < cap ? user_ncenter : cap;
}

// ---------------------------------------------------------------- reductions

double extended_sum_all(const double* m, int64_t n) {
    return tnx_traj::curve::extended_sum(m, n, 1, false);
}

void colmajor_col_sums(const double* m, int64_t rows, int64_t cols, double* out) {
    // Column j is contiguous: the row-major (cols x rows) view sums along its rows.
    tnx_traj::curve::row_sums_host(m, cols, rows, out);
}

void colmajor_col_means(const double* m, int64_t rows, int64_t cols, double* out) {
    tnx_traj::curve::row_means_host(m, cols, rows, out);
}

void colmajor_row_sums(const double* m, int64_t rows, int64_t cols, double* out) {
    // Row i of the column-major matrix is column i of the row-major (cols x rows) view.
    tnx_traj::curve::col_sums_host(m, cols, rows, out);
}

void colmajor_row_means(const double* m, int64_t rows, int64_t cols, double* out) {
    tnx_traj::curve::col_means_host(m, cols, rows, out);
}

void colmajor_col_sums_squared(const double* m, int64_t rows, int64_t cols, double* out) {
    for (int64_t j = 0; j < cols; ++j) {
        const double* column = m + j * rows;
        Ext80 total = ext80_zero();
        for (int64_t i = 0; i < rows; ++i) {
            const double square = column[i] * column[i];
            total = ext80_add_m(total, square);
        }
        out[j] = ext80_to_double(total);
    }
}

}  // namespace tnx_traj::ppt
