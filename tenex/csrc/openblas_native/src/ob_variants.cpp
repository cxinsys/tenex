// Public entry points of the two reproduced OpenBLAS builds. Both share every
// kernel; the variant only selects the Cooperlake gotoblas parameters (and the
// compiler-dependent behaviors recorded in detail::Config) for the duration
// of the call.
//   tnx_ob033: libopenblasp-r0.3.33.so (Monocle 3 reference)
//   tnx_ob034: libopenblasp-r0.3.34.so (Slingshot reference)
// Ported from OpenBLAS 0.3.33 / 0.3.34 (BSD-3-Clause, The OpenBLAS Project)
// and LAPACK 3.12.0 (modified BSD). See THIRD_PARTY_NOTICES.
#include <algorithm>
#include <cstdint>

#include "ob033_internal.h"
#include "ob_lapack_internal.h"
#include "../include/openblas033_native.h"
#include "../include/openblas034_native.h"

#define TNX_OB_DEFINE_VARIANT(NS, CONFIG)                                                        \
    namespace NS {                                                                               \
    void dgemm(const char* ta, const char* tb, const int* m, const int* n, const int* k,         \
               const double* alpha, const double* a, const int* lda, const double* b,            \
               const int* ldb, const double* beta, double* c, const int* ldc, std::size_t la,    \
               std::size_t lb) {                                                                 \
        tnx_ob033::detail::ConfigScope scope(tnx_ob033::detail::CONFIG);                         \
        tnx_ob033::detail::dgemm_entry(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, la, \
                                       lb);                                                      \
    }                                                                                            \
    void dgemv(const char* tr, const int* m, const int* n, const double* alpha, const double* a, \
               const int* lda, const double* x, const int* incx, const double* beta, double* y,  \
               const int* incy, std::size_t lt) {                                                \
        tnx_ob033::detail::ConfigScope scope(tnx_ob033::detail::CONFIG);                         \
        tnx_ob033::detail::dgemv_entry(tr, m, n, alpha, a, lda, x, incx, beta, y, incy, lt);     \
    }                                                                                            \
    void dgesv(const int* n, const int* nrhs, double* a, const int* lda, int* ipiv, double* b,   \
               const int* ldb, int* info) {                                                      \
        tnx_ob033::detail::ConfigScope scope(tnx_ob033::detail::CONFIG);                         \
        tnx_ob033::detail::dgesv_entry(n, nrhs, a, lda, ipiv, b, ldb, info);                     \
    }                                                                                            \
    double dlange(const char* norm, const int* m, const int* n, const double* a, const int* lda, \
                  double* work, std::size_t ln) {                                                \
        tnx_ob033::detail::ConfigScope scope(tnx_ob033::detail::CONFIG);                         \
        return tnx_ob033::detail::dlange_entry(norm, m, n, a, lda, work, ln);                    \
    }                                                                                            \
    void dgecon(const char* norm, const int* n, const double* a, const int* lda,                 \
                const double* anorm, double* rcond, double* work, int* iwork, int* info,         \
                std::size_t ln) {                                                                \
        tnx_ob033::detail::ConfigScope scope(tnx_ob033::detail::CONFIG);                         \
        tnx_ob033::detail::dgecon_entry(norm, n, a, lda, anorm, rcond, work, iwork, info, ln);   \
    }                                                                                            \
    }

TNX_OB_DEFINE_VARIANT(tnx_ob033, kConfig033)
TNX_OB_DEFINE_VARIANT(tnx_ob034, kConfig034)

// Pieces of the level-3 DGEMM driver of 0.3.33 (TENEX extension; see
// openblas033_native.h).
namespace tnx_ob033 {
bool dgemm_nn_takes_driver(std::int64_t m, std::int64_t n, std::int64_t k) {
    // interface/gemm.c: nothing for an empty C; the small-matrix kernels for
    // m n k <= 1e6 ("N", "N"); the level-3 driver otherwise.
    if (m <= 0 || n <= 0 || k < 0) return false;
    const double mnk = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    return mnk > 100.0 * 100.0 * 100.0;
}
std::int64_t dgemm_k_panel_floor(std::int64_t k, std::int64_t l) {
    tnx_ob033::detail::ConfigScope scope(tnx_ob033::detail::kConfig033);
    return tnx_ob033::detail::gemm_k_panel_floor(k, l);
}
bool dgemm_nn_part(std::int64_t m, std::int64_t n, std::int64_t k, double alpha, const double* a,
                   std::int64_t lda, const double* b, std::int64_t ldb, double* c, std::int64_t ldc,
                   std::int64_t row_begin, std::int64_t row_end, std::int64_t col_begin,
                   std::int64_t col_end, std::int64_t k_begin, std::int64_t k_end) {
    if (!dgemm_nn_takes_driver(m, n, k)) return false;
    tnx_ob033::detail::ConfigScope scope(tnx_ob033::detail::kConfig033);
    return tnx_ob033::detail::gemm_nn_part(m, n, k, alpha, a, lda, b, ldb, c, ldc, row_begin, row_end,
                                           col_begin, col_end, k_begin, k_end);
}
std::int64_t dgemm_nn_chain_rows(std::int64_t m, std::int64_t n, std::int64_t k) {
    if (!dgemm_nn_takes_driver(m, n, k)) return 0;
    tnx_ob033::detail::ConfigScope scope(tnx_ob033::detail::kConfig033);
    return tnx_ob033::detail::gemm_nn_chain_rows(m);
}
void dgesv_threads(const int* n, const int* nrhs, double* a, const int* lda, int* ipiv, double* b,
                   const int* ldb, int* info, std::int64_t threads) {
    tnx_ob033::detail::ConfigScope scope(tnx_ob033::detail::kConfig033);
    tnx_ob033::detail::WorkerScope workers(
        static_cast<int>(threads < 1 ? 1 : (threads > 4096 ? 4096 : threads)));
    tnx_ob033::detail::dgesv_entry(n, nrhs, a, lda, ipiv, b, ldb, info);
}
bool dgesv_zero_skipping(const int* n, const int* nrhs, double* a, const int* lda, int* ipiv, double* b,
                         const int* ldb, int* info, std::int64_t limit, std::int64_t threads) {
    if (*n < 0 || *nrhs < 0 || *lda < std::max(1, *n) || *ldb < std::max(1, *n)) return false;
    *info = 0;
    if (*n == 0) return true;
    tnx_ob033::detail::ConfigScope scope(tnx_ob033::detail::kConfig033);
    tnx_ob033::detail::WorkerScope workers(
        static_cast<int>(threads < 1 ? 1 : (threads > 4096 ? 4096 : threads)));
    tnx_ob033::detail::blasint result = 0;
    const bool done = tnx_ob033::detail::dgesv_zero_skipping_native(*n, *nrhs, a, *lda, ipiv, b, *ldb, limit,
                                                                    &result);
    *info = static_cast<int>(result);
    return done;
}
}  // namespace tnx_ob033

// DGESDD of 0.3.33 (the LAPACK copy of that release over its kernels) and the level-1 routines of the truncated
// SVD of the Monocle 3 preprocessing.
namespace tnx_ob033 {
void dgesdd(const char* jobz, const int* m, const int* n, double* a, const int* lda, double* s,
            double* u, const int* ldu, double* vt, const int* ldvt, double* work,
            const int* lwork, int* iwork, int* info, std::size_t) {
    tnx_ob033::detail::ConfigScope scope(tnx_ob033::detail::kConfig033);
    tnx_ob033::lapack::dgesdd(*jobz, *m, *n, a, *lda, s, u, *ldu, vt, *ldvt, work, *lwork, iwork,
                              info);
}
bool dgesdd_supported(char jobz, int m, int n) {
    return (jobz == 'S' || jobz == 's') && m >= 0 && n >= 0;
}
double dnrm2(const int* n, const double* x, const int* incx) {
    tnx_ob033::detail::ConfigScope scope(tnx_ob033::detail::kConfig033);
    return tnx_ob033::detail::dnrm2_f(*n, x, *incx);
}
double ddot(const int* n, const double* x, const int* incx, const double* y, const int* incy) {
    tnx_ob033::detail::ConfigScope scope(tnx_ob033::detail::kConfig033);
    return tnx_ob033::detail::ddot_f(*n, x, *incx, y, *incy);
}
void daxpy(const int* n, const double* alpha, const double* x, const int* incx, double* y, const int* incy) {
    tnx_ob033::detail::ConfigScope scope(tnx_ob033::detail::kConfig033);
    tnx_ob033::detail::daxpy_f(*n, *alpha, x, *incx, y, *incy);
}
void dscal(const int* n, const double* alpha, double* x, const int* incx) {
    tnx_ob033::detail::ConfigScope scope(tnx_ob033::detail::kConfig033);
    tnx_ob033::detail::dscal_f(*n, *alpha, x, *incx);
}
}  // namespace tnx_ob033

// DGESDD (0.3.34; LAPACK 3.12.0 Fortran over the 0.3.34 kernels).
namespace tnx_ob034 {
void dgesdd(const char* jobz, const int* m, const int* n, double* a, const int* lda, double* s,
            double* u, const int* ldu, double* vt, const int* ldvt, double* work,
            const int* lwork, int* iwork, int* info, std::size_t) {
    tnx_ob033::detail::ConfigScope scope(tnx_ob033::detail::kConfig034);
    tnx_ob033::lapack::dgesdd(*jobz, *m, *n, a, *lda, s, u, *ldu, vt, *ldvt, work, *lwork, iwork,
                              info);
}
bool dgesdd_supported(char jobz, int m, int n) {
    return (jobz == 'S' || jobz == 's') && m >= 0 && n >= 0;
}
}  // namespace tnx_ob034
