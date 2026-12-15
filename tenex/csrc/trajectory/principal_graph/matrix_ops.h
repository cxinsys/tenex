// Reference arithmetic (sums on column-major matrices, matrix products, solve without a
// right-hand side, rounding and the default principal-point count), with the results of
// the reference with OpenBLAS 0.3.33 (BSD-3-Clause).
//
// Host only. BLAS and LAPACK are reached only through the BlasLapack function pointers
// that the caller fills (see monocle3_blas_provider.h).
//
// All matrices are column-major: element (i, j) of an r x c matrix is
// m[i + j * r], zero-based.
#pragma once

#include <cstddef>
#include <cstdint>

#include "../common/traj_common.h"

namespace tnx_traj::ppt {

// Fortran-ABI (LP64) function pointers filled by the caller.
// The trailing size_t arguments are the hidden character-length arguments.
struct BlasLapack {
    void (*dgemm)(const char* transa, const char* transb, const int* m, const int* n,
                  const int* k, const double* alpha, const double* a, const int* lda,
                  const double* b, const int* ldb, const double* beta, double* c,
                  const int* ldc, size_t, size_t);
    void (*dgemv)(const char* trans, const int* m, const int* n, const double* alpha,
                  const double* a, const int* lda, const double* x, const int* incx,
                  const double* beta, double* y, const int* incy, size_t);
    void (*dgesv)(const int* n, const int* nrhs, double* a, const int* lda, int* ipiv,
                  double* b, const int* ldb, int* info);
    double (*dlange)(const char* norm, const int* m, const int* n, const double* a,
                     const int* lda, double* work, size_t);
    void (*dgecon)(const char* norm, const int* n, const double* a, const int* lda,
                   const double* anorm, double* rcond, double* work, int* iwork,
                   int* info, size_t);
    // Optional (nullptr when the provider has none): pieces of the dgemm "N","N"
    // product of matrix_product, with the per-element operations of the full call
    // (the contract of tnx_ob033::dgemm_nn_part). With them SimplePPT forms its
    // m x K products row tile by row tile instead of holding the whole matrix.
    bool (*dgemm_nn_takes_driver)(int64_t m, int64_t n, int64_t k);
    int64_t (*dgemm_k_panel_floor)(int64_t k, int64_t l);
    bool (*dgemm_nn_part)(int64_t m, int64_t n, int64_t k, double alpha, const double* a,
                          int64_t lda, const double* b, int64_t ldb, double* c, int64_t ldc,
                          int64_t row_begin, int64_t row_end, int64_t col_begin,
                          int64_t col_end, int64_t k_begin, int64_t k_end);
    // Optional: the rows [0, r) of such a product whose elements are one FMA chain
    // per K panel (tnx_ob033::dgemm_nn_chain_rows). With it SimplePPT forms the
    // distances of a cell only to the principal points that can get a non-zero weight.
    int64_t (*dgemm_nn_chain_rows)(int64_t m, int64_t n, int64_t k);
    // Optional: dgesv with up to `threads` worker threads and the result of dgesv
    // (tnx_ob033::dgesv_threads).
    void (*dgesv_threads)(const int* n, const int* nrhs, double* a, const int* lda, int* ipiv,
                          double* b, const int* ldb, int* info, int64_t threads);
    // Optional: dgesv without the products that have an exactly zero factor, the same
    // pivots, info and non-zero values (tnx_ob033::dgesv_zero_skipping); false when it
    // stops (its work passes `limit`) and a, b must be set again for dgesv.
    bool (*dgesv_zero_skipping)(const int* n, const int* nrhs, double* a, const int* lda, int* ipiv,
                                double* b, const int* ldb, int* info, int64_t limit, int64_t threads);
};

// Matrix product A B with A r x c and B c x q; out is r x q. BLAS routine used: for
// q == 1 the matrix-vector product DGEMV "N" with A; else for r == 1 DGEMV "T" with B
// and the vector A; else DGEMM "N","N". With the BLAS of the reference
// (OpenBLAS 0.3.33) the bits equal those of the reference product.
// Non-finite input -> unsupported. Dimensions beyond the LP64 integer range -> unsupported.
// c == 0 gives a zero matrix (no BLAS call).
Status matrix_product(const BlasLapack& blas, const double* a, int64_t r, int64_t c,
                      const double* b, int64_t q, double* out /* r x q */);

// A^T B: A is c x r (transposed explicitly into an r x c copy first), B is c x q.
Status transposed_copy_product(const BlasLapack& blas, const double* a, int64_t c, int64_t r,
                               const double* b, int64_t q, double* out /* r x q */);

// A^T B for A (c x r) and B (c x q) without the explicit copy; out is r x q. BLAS routine
// used: DGEMV "T" when r == 1 or q == 1, otherwise DGEMM "T","N".
Status transposed_product(const BlasLapack& blas, const double* a, int64_t c, int64_t r,
                          const double* b, int64_t q, double* out);

// Inverse of Q (K x K), with the result of the reference solve. The inverse is computed by
// DGESV on an identity right-hand side; it is then rejected if the 1-norm reciprocal
// condition number (DGECON with the norm DLANGE "1" of the input Q) is below
// DBL_EPSILON = 2^-52. Errors -> reference_error with the reason in diagnostics->message:
// a zero pivot of the LU factorization (its position is given), or a reciprocal
// condition number below 2^-52 (its value is given).
// Non-finite input -> unsupported.
// With threads > 1 and the provider's dgesv_threads, the solve runs on up to `threads`
// workers (the same result). From K = 256 on, with the provider's dgesv_zero_skipping,
// the solve forms only the products whose factors are both non-zero (the same pivots,
// info and non-zero values; zeros of the inverse may differ in sign).
Status matrix_inverse(const BlasLapack& blas, const double* q, int64_t K, double* inverse,
                      Diagnostics* diagnostics, int64_t threads = 1);

// round((communities * 15) * log10(cells)) (ties to even), before capping.
int64_t default_node_count(int64_t communities, int64_t cells);
// Resolved count: user_ncenter == 0 -> min(default, cells - 1);
// otherwise min(cells - 1, user_ncenter).
int64_t resolve_center_count(int64_t communities, int64_t cells, int64_t user_ncenter /*0 = none*/);

// ---- Reductions on column-major matrices, computed with the binary80 sums of
// tnx_traj::curve (curve/curve_reductions.h; binary80 accumulation from +0). ----
// Sum of the n entries of m in storage order (with the overflow rule of extended_sum).
double extended_sum_all(const double* m, int64_t n);
// Column sums and means of M: terms of column j in increasing row order; out has cols entries.
void colmajor_col_sums(const double* m, int64_t rows, int64_t cols, double* out);
void colmajor_col_means(const double* m, int64_t rows, int64_t cols, double* out);
// Column sums of the squares of M: each square rounded in binary64 first.
void colmajor_col_sums_squared(const double* m, int64_t rows, int64_t cols, double* out);
// Row sums and means of M: terms of row i in increasing column order; out has rows entries.
void colmajor_row_sums(const double* m, int64_t rows, int64_t cols, double* out);
void colmajor_row_means(const double* m, int64_t rows, int64_t cols, double* out);

}  // namespace tnx_traj::ppt
