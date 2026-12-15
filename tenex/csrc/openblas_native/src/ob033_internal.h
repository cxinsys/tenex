// Internal declarations of the OpenBLAS 0.3.33 (Cooperlake/SkylakeX, one
// thread) operation-order reproduction. See include/openblas033_native.h for
// the overview and THIRD_PARTY_NOTICES for the license texts. Compile every
// file with -ffp-contract=off: each fused multiply-add of the library is an
// explicit std::fma or vfmadd intrinsic, every other operation is rounded
// separately.
#pragma once

#include <cstddef>
#include <cstdint>

namespace tnx_ob033 {
namespace detail {

using blasint = int;     // LP64 Fortran INTEGER
using blaslong = long;   // BLASLONG

// ---- library variant ---------------------------------------------------
// Parameters of the Cooperlake gotoblas table of each reproduced library
// and the compiler behaviors that differ between the two builds. The public
// entry points of tnx_ob033 (0.3.33, conda-forge GCC 14.3) and tnx_ob034
// (0.3.34, conda-forge GCC 15.3) select their variant for the duration of the
// call (thread local).
struct Config {
    int version;          // 33 or 34
    blaslong gemm_p;      // dgemm_p: 192 (0.3.33), 512 (0.3.34)
    blaslong gemm_q;      // dgemm_q: 384, 512
    blaslong gemm_r;      // dgemm_r: 43472, 32240 (BUFFER_SIZE = 32 << 22)
    // GCC 15 (0.3.34 build) vectorized three m3-tail loops of dgemv_n_4.c /
    // dgemv_t_4.c and, in the vector copies, fused the products in source
    // order (fma(a3,x3, fma(a2,x2, fma(a1,x1, a0*x0)))) instead of the scalar
    // form fma(.., fma(a0,x0, a1*x1)). See level-2 code.
    bool gemv_vector_tails;
};
extern const Config kConfig033;
extern const Config kConfig034;
const Config& cfg();
class ConfigScope {
public:
    explicit ConfigScope(const Config& c);
    ~ConfigScope();
    ConfigScope(const ConfigScope&) = delete;
    ConfigScope& operator=(const ConfigScope&) = delete;
private:
    const Config* saved_;
};
// Worker threads that the calling thread lends to the loops of DGESV whose
// iterations are independent (the trailing updates of GETRF over row blocks,
// its TRSM over columns, and the right-hand-side columns of GETRS). One by
// default; set for a call by WorkerScope (thread local). The workers run with
// the caller's variant (Config) and SSE control register, and every element
// gets the operations of the one-thread call.
int workers();
class WorkerScope {
public:
    explicit WorkerScope(int count);
    ~WorkerScope();
    WorkerScope(const WorkerScope&) = delete;
    WorkerScope& operator=(const WorkerScope&) = delete;
private:
    int saved_;
};
// Calls body(begin, end) for contiguous ranges that partition [0, n), with up
// to workers() threads (fewer when a range would get less than `grain` items).
// body must not throw.
void parallel_ranges(blaslong n, blaslong grain, void (*body)(blaslong begin, blaslong end, void* context),
                     void* context);
template <class Body>
void parallel_ranges(blaslong n, blaslong grain, const Body& body) {
    parallel_ranges(n, grain, [](blaslong begin, blaslong end, void* context) {
        (*static_cast<const Body*>(context))(begin, end);
    }, const_cast<void*>(static_cast<const void*>(&body)));
}

inline blaslong gemm_p() { return cfg().gemm_p; }
inline blaslong gemm_q() { return cfg().gemm_q; }
inline blaslong gemm_r() { return cfg().gemm_r; }

// ---- fixed parameters of the Cooperlake table (both versions) -------------
constexpr blaslong kUnrollM = 16;      // dgemm_unroll_m
constexpr blaslong kUnrollN = 2;       // dgemm_unroll_n
constexpr blaslong kDtbEntries = 64;   // dtb_entries
constexpr blaslong kGemvNbMax = 2048;  // NBMAX of dgemv_n_4.c / dgemv_t_4.c

// ---- level 1 kernels (OpenBLAS *_k entry points) --------------------------
double dasum_k(blaslong n, const double* x, blaslong incx);
double ddot_k(blaslong n, const double* x, blaslong incx, const double* y, blaslong incy);
void daxpy_k(blaslong n, double da, const double* x, blaslong incx, double* y, blaslong incy);
// flag = 1: the dscal_ interface call (multiply even when da == 0);
// flag = 0: kernel-internal call (da == 0 stores zeros).
void dscal_k(blaslong n, double da, double* x, blaslong incx, int flag);
// iamax_sse2.S (USE_ABS): one-based index; may exceed n for NaN inputs.
blaslong idamax_k(blaslong n, const double* x, blaslong incx);
void dcopy_k(blaslong n, const double* x, blaslong incx, double* y, blaslong incy);

// ---- level 1 Fortran interfaces (argument handling of interface/*.c) -------
double dasum_f(blasint n, const double* x, blasint incx);
double ddot_f(blasint n, const double* x, blasint incx, const double* y, blasint incy);
void daxpy_f(blasint n, double alpha, const double* x, blasint incx, double* y, blasint incy);
void dscal_f(blasint n, double alpha, double* x, blasint incx);
blasint idamax_f(blasint n, const double* x, blasint incx);
void dcopy_f(blasint n, const double* x, blasint incx, double* y, blasint incy);

// ---- level 2 kernels ------------------------------------------------------
void dgemv_n_k(blaslong m, blaslong n, double alpha, const double* a, blaslong lda,
               const double* x, blaslong incx, double* y, blaslong incy);
void dgemv_t_k(blaslong m, blaslong n, double alpha, const double* a, blaslong lda,
               const double* x, blaslong incx, double* y, blaslong incy);
// driver/level2 trsv_L.c / trsv_U.c variants used by getrs and dlatrs.
void dtrsv_nlu(blaslong n, const double* a, blaslong lda, double* b, blaslong incb);
void dtrsv_nun(blaslong n, const double* a, blaslong lda, double* b, blaslong incb);
void dtrsv_tun(blaslong n, const double* a, blaslong lda, double* b, blaslong incb);
void dtrsv_tlu(blaslong n, const double* a, blaslong lda, double* b, blaslong incb);
// dtrsv_ Fortran interface (uplo, trans, diag already decoded).
void dtrsv_f(char uplo, char trans, char diag, blasint n, const double* a, blasint lda, double* x,
             blasint incx);

// ---- level 3 --------------------------------------------------------------
// dgemm_kernel_16x2_skylakex: C(i,j) = fma(acc(i,j), alpha, C(i,j)) where acc
// is the tile-dependent accumulation of A(i,l) * B(l,j), l < k. A(i,l) =
// a[i + l*lda], B(l,j) = b[l + j*ldb] (column-major views, packing does not
// change the arithmetic). Column tiles 12 (repeated), 10, 8, 6, 4, 2, 1;
// row tiles 16 (repeated), 8, 4, 2, 1; 12-column tiles keep 2 partial sums in
// 4-row tiles and 4 in 2- and 1-row tiles, every other element is one FMA
// chain.
void gemm_kernel(blaslong m, blaslong n, blaslong k, double alpha, const double* a,
                 blaslong lda, const double* b, blaslong ldb, double* c, blaslong ldc);
// gemm_kernel restricted to rows [i0, i1) and columns [j0, j1) of the m x n
// block (a, b, c point at A(i0, 0), B(0, j0), C(i0, j0)); the same operations
// per element.
void gemm_kernel_part(blaslong m, blaslong n, blaslong k, double alpha, const double* a,
                      blaslong lda, const double* b, blaslong ldb, double* c, blaslong ldc,
                      blaslong i0, blaslong i1, blaslong j0, blaslong j1);
// Level-3 driver ("N", "N") pieces: the length of the K panel that starts at
// ls, the largest panel start <= l, and the elements of rows [r0, r1),
// columns [c0, c1) over the panels [k0, k1) (panel boundaries; with k0 = 0 the
// block is first set to +0). a, b, c point at A(r0, k0), B(k0, c0), C(r0, c0).
blaslong gemm_panel_length(blaslong K, blaslong ls);
blaslong gemm_k_panel_floor(blaslong K, blaslong l);
bool gemm_nn_part(blaslong M, blaslong N, blaslong K, double alpha, const double* a, blaslong lda,
                  const double* b, blaslong ldb, double* c, blaslong ldc, blaslong r0, blaslong r1,
                  blaslong c0, blaslong c1, blaslong k0, blaslong k1);
// The rows [0, r) of an M-row product whose elements are one FMA chain per K
// panel: every row of the first row block, and in a later block the rows
// below its largest multiple of 8 (only the last block can end in a 4/2/1-row
// tail). Returns r.
blaslong gemm_nn_chain_rows(blaslong M);

// ---- SIMD-dispatched element kernels (identical arithmetic per element) ----
enum ChainStore : int {
    kStoreFma = 0,      // C = fma(acc, alpha, C)            (GEMM kernel SAVE)
    kStoreMul = 1,      // C = acc * alpha                    (small kernel, beta = 0)
    kStoreMulBeta = 2,  // C = fma(C, beta, acc * alpha)      (small kernel, beta != 0)
};
struct KernelTable {
    // acc(i,j) = fma chain over l = 0..k-1 of A(i,l) * B(l,j) from +0, then
    // the store. Rows i < m, columns j < n.
    void (*chain)(blaslong m, blaslong n, blaslong k, double alpha, double beta, int store,
                  const double* a, blaslong lda, const double* b, blaslong ldb, double* c,
                  blaslong ldc);
    // dgemv_kernel_4x4 of dgemv_n_microk_skylakex-4.c over nb rows (nb % 4 == 0):
    // y[r] = fma(fma(a3,x3,fma(a2,x2,fma(a0,x0,a1*x1))), alpha, y[r]).
    void (*gemv_n_4x4)(blaslong nb, const double* a0, const double* a1, const double* a2,
                       const double* a3, const double* x, double* y, double alpha);
    // dgemv_kernel_4x4 of dgemv_t_microk_haswell-4.c: four columns, four
    // lanes (row mod 4) each, y[c] = (l0 + l2) + (l1 + l3). nb % 4 == 0.
    void (*gemv_t_4x4)(blaslong nb, const double* a0, const double* a1, const double* a2,
                       const double* a3, const double* x, double* y);
    // solve() of kernel/generic/trsm_kernel_LT.c for one diagonal tile of h
    // rows and ncols right-hand-side columns: for i ascending, for each
    // column, bb = x[i] (times inv[i] unless unit), x[i] = bb, then
    // x[q] = fnmadd(bb, t[q + i*ldt], x[q]) for q = i+1..h-1.
    void (*trsm_solve_lt)(blaslong h, blaslong ncols, const double* t, blaslong ldt, double* x,
                          blaslong ldx, int unit, const double* inv);
    // solve() of kernel/generic/trsm_kernel_LN.c: i descending, bb = x[i] *
    // inv[i], x[q] = fnmadd(bb, t[q + i*ldt], x[q]) for q = 0..i-1.
    void (*trsm_solve_ln)(blaslong h, blaslong ncols, const double* t, blaslong ldt, double* x,
                          blaslong ldx, const double* inv);
    // Contiguous DAXPY kernel: y[i] = fma(da, x[i], y[i]), i < n.
    void (*axpy)(blaslong n, double da, const double* x, double* y);
};
const KernelTable& kernels();
// Thread-local scratch of at least n doubles (defined outside the SIMD
// translation units so that no shared inline code is compiled for them).
double* scratch(std::size_t n);
extern const KernelTable kScalarKernels;
extern const KernelTable kAvx2Kernels;
extern const KernelTable kAvx512Kernels;

// ---- LAPACK pieces ----------------------------------------------------------
// getrf_single + getrs_N_single (gesv path); returns info.
blasint dgesv_native(blasint n, blasint nrhs, double* a, blasint lda, blasint* ipiv, double* b,
                     blasint ldb);
// dgesv_native without the products that have an exactly zero factor (the same values;
// see ob033_lapack.cpp). Returns false, with a and b partly overwritten, when its work
// passes `limit` or a value is not finite; *info as dgesv_native otherwise.
bool dgesv_zero_skipping_native(blasint n, blasint nrhs, double* a, blasint lda, blasint* ipiv, double* b,
                                blasint ldb, std::int64_t limit, blasint* info);
double dlange_native(char norm, blasint m, blasint n, const double* a, blasint lda,
                     double* work);
void dgecon_native(char norm, blasint n, const double* a, blasint lda, double anorm,
                   double* rcond, double* work, blasint* iwork, blasint* info);

// Fortran entry points (argument handling of the interfaces) used by the
// public tnx_ob033 / tnx_ob034 functions after selecting the variant.
void dgemm_entry(const char* transa, const char* transb, const int* m, const int* n,
                 const int* k, const double* alpha, const double* a, const int* lda,
                 const double* b, const int* ldb, const double* beta, double* c, const int* ldc,
                 std::size_t, std::size_t);
void dgemv_entry(const char* trans, const int* m, const int* n, const double* alpha,
                 const double* a, const int* lda, const double* x, const int* incx,
                 const double* beta, double* y, const int* incy, std::size_t);
void dgesv_entry(const int* n, const int* nrhs, double* a, const int* lda, int* ipiv, double* b,
                 const int* ldb, int* info);
double dlange_entry(const char* norm, const int* m, const int* n, const double* a,
                    const int* lda, double* work, std::size_t);
void dgecon_entry(const char* norm, const int* n, const double* a, const int* lda,
                  const double* anorm, double* rcond, double* work, int* iwork, int* info,
                  std::size_t);

// OpenBLAS xerbla message (driver/others/xerbla.c format) on stdout.
void xerbla(const char* name, blasint info);

}  // namespace detail
}  // namespace tnx_ob033
