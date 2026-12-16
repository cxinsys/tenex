// Additional OpenBLAS kernels reached by DGESDD (Cooperlake/SkylakeX, one
// thread), shared by the 0.3.33 and 0.3.34 variants (identical sources):
//   DNRM2  kernel/x86_64/nrm2.S (x87: four extended-precision partial sums,
//          fsqrt in extended precision, one rounding to double at the end)
//   DGER   interface/ger.c + kernel/generic/ger.c (one AXPY per column with
//          alpha*y[j] rounded first)
//   DROT   interface/rot.c + kernel/x86_64/drot.c (generic SIMD path for
//          COOPERLAKE: x' = fma(c, x, s*y), y' = fma(c, y, -(s*x)); the 0.3.34
//          build takes another form for some elements, see drot_k)
//   DSWAP  swap_sse2.S
//   DTRMM  interface/trsm.c (TRMM) + driver/level3/trmm_L.c / trmm_R.c with
//          the TRMM kernels of dgemm_kernel_16x2_skylakex.c. Reproduced for a
//          triangle dimension <= GEMM_Q (every DLARFB of DGESDD: the block size
//          32) and, on the left side, an other dimension <= GEMM_P: B := alpha*B
//          (GEMM_BETA), then every element of the first GEMM_P rows is one FMA
//          chain over the triangle in ascending order (that row block is
//          processed in column chunks of 3*GEMM_UNROLL_N, so no 12-column tile
//          with partial sums occurs); on the right side the later blocks of
//          GEMM_P rows are one kernel call over all columns, whose 12-column
//          tiles keep partial sums in their 4-, 2- and 1-row tiles.
// Compile with -ffp-contract=off. Long double is the x87 80-bit format.
//
// Ported from OpenBLAS 0.3.33/0.3.34 (BSD-3-Clause, The OpenBLAS Project;
// nrm2.S, ger.c, trmm_L.c, trmm_R.c BSD, The University of Texas at Austin).
// See THIRD_PARTY_NOTICES.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include <cfloat>
#include <limits>
#include "../../dpt_arnaud/f80.h"

#include "ob033_internal.h"
#include "ob_lapack_internal.h"

namespace tnx_ob033 {
namespace detail {

// ------------------------------------------------------------------ DNRM2
double dnrm2_k(blaslong n, const double* x, blaslong incx) {
    if (n <= 0 || incx == 0) return 0.0;  // fldz; fsqrt(0)
#if LDBL_MANT_DIG != 64 || defined(TNX_FORCE_PORTABLE_FLOAT80)
    std::vector<double> values(n);
    bool infinite = false;
    for (blaslong i = 0; i < n; ++i) {
        values[i] = x[i * incx];
        if (std::isnan(values[i])) return values[i];
        infinite = infinite || std::isinf(values[i]);
    }
    if (infinite) return std::numeric_limits<double>::infinity();
    return tnx_dpt::f80_nrm2_sequential(n, values.data());
#else
    long double a = 0.0L, b = 0.0L, c = 0.0L, d = 0.0L;
    blaslong i = 0;
    auto sq = [](double v) { return static_cast<long double>(v) * static_cast<long double>(v); };
    const blaslong blocks = n >> 3;
    for (blaslong blk = 0; blk < blocks; ++blk) {
        for (int half = 0; half < 2; ++half) {
            const long double s0 = sq(x[(i + 0) * incx]);
            const long double s1 = sq(x[(i + 1) * incx]);
            const long double s2 = sq(x[(i + 2) * incx]);
            const long double s3 = sq(x[(i + 3) * incx]);
            d = d + s3;
            c = c + s2;
            b = b + s1;
            a = a + s0;
            i += 4;
        }
    }
    for (; i < n; ++i) a = a + sq(x[i * incx]);
    c = c + a;  // .L998: faddp st(2); faddp st(1); faddp st(1)
    c = c + b;
    d = d + c;
    const long double r = sqrtl(d);
    return static_cast<double>(r);
#endif
}

double dnrm2_f(blasint n, const double* x, blasint incx) {
    if (n <= 0) return 0.0;
    if (incx == 0) return std::fabs(x[0]) * std::sqrt(static_cast<double>(n));
    if (incx < 0) x -= static_cast<blaslong>(n - 1) * incx;
    return dnrm2_k(n, x, incx);
}

// ------------------------------------------------------------------- DGER
void dger_f(blasint m, blasint n, double alpha, const double* x, blasint incx, const double* y,
            blasint incy, double* a, blasint lda) {
    if (m == 0 || n == 0) return;
    if (alpha == 0.0) return;
    if (incy < 0) y -= static_cast<blaslong>(n - 1) * incy;
    if (incx < 0) x -= static_cast<blaslong>(m - 1) * incx;
    std::vector<double> buffer;
    const double* X = x;
    if (incx != 1) {
        buffer.resize(static_cast<std::size_t>(m));
        dcopy_k(m, x, incx, buffer.data(), 1);
        X = buffer.data();
    }
    for (blaslong j = 0; j < n; ++j) daxpy_k(m, alpha * y[j * incy], X, 1, a + j * lda, 1);
}

// ------------------------------------------------------------------- DROT
// kernel/x86_64/drot.c as built for COOPERLAKE (the SKYLAKEX microkernel is
// not selected; the library runs the universal-intrinsics path and the
// scalar loops of rot_compute as vectorized by GCC 15):
//  * scalar form:     x' = fma(c, x, s*y),  y' = fma(c, y, -(s*x))
//  * GCC vector form: x' = fma(c, x, s*y),  y' = fma(-s, x, c*y)
// incx == incy == 1: elements [0, n & -8) in the intrinsics loops (scalar
// form); the rest (rem < 8) takes the vector form for 4 elements when
// rem >= 4 and &x[i], &y[i] are at least 64 bytes apart, the scalar form
// otherwise. Other increments: vector form for pairs (n >> 1 of them) when
// n >= 5, both increments are nonzero and the address ranges of x and y do
// not overlap, the odd last element and every other case in scalar form.
namespace {
inline void rot_scalar(double* x, double* y, double c, double s) {
    const double xv = *x, yv = *y;
    *x = std::fma(c, xv, s * yv);
    *y = std::fma(c, yv, -(s * xv));
}
inline void rot_vector(double* x, double* y, double c, double s) {
    const double xv = *x, yv = *y;
    *x = std::fma(c, xv, s * yv);
    *y = std::fma(-s, xv, c * yv);
}
}  // namespace

void drot_k(blaslong n, double* x, blaslong incx, double* y, blaslong incy, double c, double s) {
    if (n <= 0) return;
    if (cfg().version == 33) {
        // The GCC 14 build of 0.3.33 computes every element, for every increment and alignment, in the
        // scalar form.
        for (blaslong i = 0; i < n; ++i) rot_scalar(x + i * incx, y + i * incy, c, s);
        return;
    }
    if (incx == 1 && incy == 1) {
        const blaslong i0 = static_cast<blaslong>(static_cast<int>(n) & -8);
        blaslong i = 0;
        for (; i < i0; ++i) rot_scalar(x + i, y + i, c, s);
        const blaslong rem = n - i;
        if (rem >= 4) {
            const auto xa = reinterpret_cast<std::uintptr_t>(x + i);
            const auto ya = reinterpret_cast<std::uintptr_t>(y + i);
            const bool apart = (xa >= ya + 64) || (ya >= xa + 64);
            if (apart) {
                for (blaslong t = 0; t < 4; ++t, ++i) rot_vector(x + i, y + i, c, s);
            }
        }
        for (; i < n; ++i) rot_scalar(x + i, y + i, c, s);
        return;
    }
    bool vec = n >= 5 && incx != 0 && incy != 0;
    if (vec) {
        const auto xb = reinterpret_cast<std::intptr_t>(x);
        const auto yb = reinterpret_cast<std::intptr_t>(y);
        const std::intptr_t dx = static_cast<std::intptr_t>(n - 1) * incx * 8;
        const std::intptr_t dy = static_cast<std::intptr_t>(n - 1) * incy * 8;
        const std::intptr_t x_hi = xb + (dx >= 0 ? dx : 0), x_lo = xb + (dx >= 0 ? 0 : dx);
        const std::intptr_t y_hi = yb + (dy >= 0 ? dy : 0), y_lo = yb + (dy >= 0 ? 0 : dy);
        vec = (static_cast<std::uintptr_t>(x_hi) < static_cast<std::uintptr_t>(y_lo)) ||
              (static_cast<std::uintptr_t>(y_hi) < static_cast<std::uintptr_t>(x_lo));
    }
    blaslong i = 0;
    if (vec) {
        const blaslong pairs = n >> 1;
        for (; i < 2 * pairs; ++i) rot_vector(x + i * incx, y + i * incy, c, s);
    }
    for (; i < n; ++i) rot_scalar(x + i * incx, y + i * incy, c, s);
}

void drot_f(blasint n, double* x, blasint incx, double* y, blasint incy, double c, double s) {
    if (n <= 0) return;
    if (incx < 0) x -= static_cast<blaslong>(n - 1) * incx;
    if (incy < 0) y -= static_cast<blaslong>(n - 1) * incy;
    drot_k(n, x, incx, y, incy, c, s);
}

// ------------------------------------------------------------------ DSWAP
void dswap_f(blasint n, double* x, blasint incx, double* y, blasint incy) {
    if (n <= 0) return;
    if (incx < 0) x -= static_cast<blaslong>(n - 1) * incx;
    if (incy < 0) y -= static_cast<blaslong>(n - 1) * incy;
    blaslong ix = 0, iy = 0;
    for (blaslong i = 0; i < n; ++i) {
        const double t = x[ix];
        x[ix] = y[iy];
        y[iy] = t;
        ix += incx;
        iy += incy;
    }
}

// ------------------------------------------------------------------ DTRMM
void dtrmm_f(char side, char uplo, char transa, char diag, blasint m, blasint n, double alpha,
             const double* a, blasint lda, double* b, blasint ldb) {
    auto up = [](char ch) { return (ch >= 'a' && ch <= 'z') ? static_cast<char>(ch - 32) : ch; };
    side = up(side);
    uplo = up(uplo);
    transa = up(transa);
    diag = up(diag);
    const bool left = (side == 'L');
    const bool upper = (uplo == 'U');
    const bool trans = (transa == 'T' || transa == 'C');
    const bool unit = (diag == 'U');
    const blasint nrowa = left ? m : n;
    blasint info = 0;
    if (ldb < std::max(1, m)) info = 11;
    if (lda < std::max(1, nrowa)) info = 9;
    if (n < 0) info = 6;
    if (m < 0) info = 5;
    if (!(diag == 'U' || diag == 'N')) info = 4;
    if (!(transa == 'N' || transa == 'T' || transa == 'R' || transa == 'C')) info = 3;
    if (!(uplo == 'U' || uplo == 'L')) info = 2;
    if (!(side == 'L' || side == 'R')) info = 1;
    if (info) {
        xerbla("DTRMM ", info);
        return;
    }
    if (m == 0 || n == 0) return;
    const blaslong tri = left ? m : n, other = left ? n : m;
    if (tri > gemm_q() || (left && other > gemm_p())) {
        throw std::runtime_error("DTRMM beyond one GEMM block is outside the supported domain");
    }
    // GEMM_BETA with beta = alpha (B := alpha * B), zero and return for 0.
    if (alpha != 1.0) {
        for (blaslong j = 0; j < n; ++j)
            for (blaslong i = 0; i < m; ++i) {
                double& v = b[i + j * ldb];
                v = (alpha == 0.0) ? 0.0 : v * alpha;
            }
        if (alpha == 0.0) return;
    }
    // op(A)(r, c) for the triangle, unit diagonal = 1.
    auto opa = [&](blaslong r, blaslong c) -> double {
        if (r == c && unit) return 1.0;
        return trans ? a[c + r * lda] : a[r + c * lda];
    };
    std::vector<double> src(static_cast<std::size_t>(m) * n);  // B is packed before the kernels
    for (blaslong j = 0; j < n; ++j)
        for (blaslong i = 0; i < m; ++i) src[i + j * m] = b[i + j * ldb];
    if (!left) {
        // B(i, j) = sum_l B(i, l) * op(A)(l, j), l ascending in the triangle
        // (trmm_R.c, columns in chunks of 6/2/1 aligned to even columns).
        // op(A) lower (lower/no-trans, upper/trans): dtrmm_kernel_RT, k range
        // of column pair p starting at its first column, so the odd column of
        // a pair begins with one zero term (no effect). op(A) upper
        // (upper/no-trans, lower/trans): dtrmm_kernel_RN, k range [0, end of
        // the pair), so an even column j < n-1 ends with the zero term
        // B(i, j+1) * 0 of the packed triangle (turns -0 into +0).
        // Each column is one FMA chain over a contiguous l range, computed
        // with the dispatched chain kernel (C = acc * 1) on the packed column
        // of op(A) (the trailing zero term included as a zero entry).
        const bool op_upper = (upper != trans);
        std::vector<double> col(static_cast<std::size_t>(n) + 1);
        for (blaslong j = 0; j < n; ++j) {
            blaslong l0, l1;  // [l0, l1): triangle part of column j
            if (op_upper) {
                l0 = 0;
                l1 = j + 1;
            } else {
                l0 = j;
                l1 = n;
            }
            blaslong len = 0;
            for (blaslong l = l0; l < l1; ++l) col[len++] = opa(l, j);
            if (op_upper && (j % 2 == 0) && j + 1 < n) col[len++] = 0.0;  // B(i, j+1) * 0
            kernels().chain(m, 1, len, 1.0, 0.0, kStoreMul, src.data() + l0 * m, m, col.data(), len,
                            b + j * ldb, ldb);
        }
        // Rows from GEMM_P on (trmm_R.c, is >= min_i): one TRMM kernel call over all n columns for
        // each block of GEMM_P rows (offset 0). Row tiles 16 * floor(min_i / 16), then 8, 4, 2, 1
        // (bits of min_i % 16); column tiles 12, ..., then 10, 8, 6, 4, 2, 1. Every element is the
        // chain above except in the 12-column tiles of the 4-, 2- and 1-row tiles, whose main k loop
        // keeps 2 (4 rows) or 4 (2 and 1 rows) partial sums (lane = k offset from the loop start),
        // merged (w0+w1) or (w0+w1)+(w2+w3), the remaining terms fused afterwards.
        //   op(A) upper (dtrmm_kernel_RN): HEAD off = c + 2 for the tile at column c; the main loop
        //     runs k in [0, c + 2) for every column of the tile, then column pair p adds k in
        //     [c + 2, c + 2p + 2) one at a time.
        //   op(A) lower (dtrmm_kernel_RT): column pair p first takes k in [c + 2p, c + 10) one at a
        //     time into lane 0, then the main loop runs k in [c + 10, n).
        // The zero entries of the packed triangle inside these ranges are terms like the others.
        const blaslong n12 = (n / 12) * 12;
        if (m > gemm_p() && n12 > 0) {
            auto entry = [&](blaslong l, blaslong j) -> double {  // packed op(A)(l, j)
                const bool inside = op_upper ? (l <= j) : (l >= j);
                return inside ? opa(l, j) : 0.0;
            };
            auto element = [&](blaslong i, blaslong j, int lanes) -> double {
                const blaslong c = (j / 12) * 12, pair = (j - c) / 2;
                const double* bi = &src[static_cast<std::size_t>(i)];
                auto term = [&](blaslong l) { return bi[l * m]; };
                double w[4] = {0.0, 0.0, 0.0, 0.0};
                blaslong k0, k1;
                if (op_upper) {
                    k0 = 0;
                    k1 = c + 2;
                } else {
                    for (blaslong l = c + 2 * pair; l < c + 10; ++l) w[0] = std::fma(term(l), entry(l, j), w[0]);
                    k0 = c + 10;
                    k1 = n;
                }
                const blaslong count = k1 - k0;
                double acc;
                blaslong l = k0;
                if (count >= lanes) {
                    const blaslong grouped = (count / lanes) * lanes;
                    for (blaslong t = 0; t < grouped; ++t, ++l)
                        w[t % lanes] = std::fma(term(l), entry(l, j), w[t % lanes]);
                    acc = (lanes == 2) ? (w[0] + w[1]) : ((w[0] + w[1]) + (w[2] + w[3]));
                } else {
                    acc = w[0];
                }
                for (; l < k1; ++l) acc = std::fma(term(l), entry(l, j), acc);
                if (op_upper)
                    for (blaslong t = c + 2; t < c + 2 * pair + 2; ++t) acc = std::fma(term(t), entry(t, j), acc);
                return acc;
            };
            for (blaslong is = gemm_p(); is < m; is += gemm_p()) {
                const blaslong min_i = std::min<blaslong>(m - is, gemm_p());
                const blaslong rest = min_i % 16;
                blaslong r = is + (min_i / 16) * 16 + (rest & 8);
                for (int h : {4, 2, 1}) {
                    if (!(rest & h)) continue;
                    const int lanes = (h == 4) ? 2 : 4;
                    for (blaslong i = r; i < r + h; ++i)
                        for (blaslong j = 0; j < n12; ++j) b[i + j * ldb] = element(i, j, lanes);
                    r += h;
                }
            }
        }
    } else {
        // Left side: only upper, no transpose (trmm_L.c branch UPPER && !TRANSA
        // with the dtrmm_kernel_LN = BACKWARDS kernel) is reproduced.
        if (!(upper && !trans)) {
            throw std::runtime_error("DTRMM on the left side other than U/N is outside the supported domain");
        }
        // Rows [0, min_i) (min_i = m rounded down to 16 if m > 16) are computed
        // in column chunks of 6/2/1: one FMA chain over l = i..m-1 per element.
        // Rows [min_i, m) are one TRMM_KERNEL call over the full width: row
        // tiles 8, 4, 2, 1 (bits of m - min_i), each tile accumulating l from
        // its first row r to m-1 (zeros of the packed triangle included); in
        // the 12-column tiles the 4-row tile keeps 2 partial sums and the 2-
        // and 1-row tiles keep 4 (lane (l - r) % lanes over the first
        // (m - r) / lanes * lanes terms, merged (w0+w1) or (w0+w1)+(w2+w3),
        // the remaining terms fused afterwards).
        const blaslong mm = m;
        blaslong min_i = std::min<blaslong>(mm, gemm_p());
        if (min_i > kUnrollM) min_i = (min_i / kUnrollM) * kUnrollM;
        auto at = [&](blaslong i, blaslong l) -> double {  // packed triangle element
            if (l < i) return 0.0;
            return opa(i, l);
        };
        for (blaslong j = 0; j < n; ++j)
            for (blaslong i = 0; i < min_i; ++i) {
                double acc = 0.0;
                for (blaslong l = i; l < mm; ++l) acc = std::fma(opa(i, l), src[l + j * m], acc);
                b[i + j * ldb] = acc;
            }
        const blaslong n12 = (n / 12) * 12;
        blaslong r = min_i;
        auto tile = [&](blaslong h, int lanes) {
            for (blaslong j = 0; j < n; ++j)
                for (blaslong i = r; i < r + h; ++i) {
                    const double* bc = &src[j * m];
                    double out;
                    if (j < n12 && lanes > 1) {
                        double w[4] = {0.0, 0.0, 0.0, 0.0};
                        const blaslong cnt = mm - r;
                        const blaslong grouped = cnt / lanes * lanes;
                        for (blaslong t = 0; t < grouped; ++t) {
                            const blaslong l = r + t;
                            w[t % lanes] = std::fma(at(i, l), bc[l], w[t % lanes]);
                        }
                        w[0] = w[0] + w[1];
                        if (lanes == 4) {
                            w[2] = w[2] + w[3];
                            w[0] = w[0] + w[2];
                        }
                        for (blaslong t = grouped; t < cnt; ++t) {
                            const blaslong l = r + t;
                            w[0] = std::fma(at(i, l), bc[l], w[0]);
                        }
                        out = w[0];
                    } else {
                        double acc = 0.0;
                        for (blaslong l = r; l < mm; ++l) acc = std::fma(at(i, l), bc[l], acc);
                        out = acc;
                    }
                    b[i + j * ldb] = out;
                }
            r += h;
        };
        const blaslong rem = mm - min_i;
        if (rem & 8) tile(8, 1);
        if (rem & 4) tile(4, 2);
        if (rem & 2) tile(2, 4);
        if (rem & 1) tile(1, 4);
    }
}

// ------------------------------------------------------------------ DTRMV
// interface/trmv.c + driver/level2/trmv_U.c (NUN): blocks of DTB_ENTRIES;
// block is > 0 first adds A(0:is, is:is+min) * B(is:is+min) with the GEMV_N
// kernel, then inside the block, for i ascending, B(is:is+i) += B(is+i) *
// A(is:is+i, is+i) (AXPY) and B(is+i) *= A(is+i, is+i).
void dtrmv_f(char uplo, char trans, char diag, blasint n, const double* a, blasint lda, double* x,
             blasint incx) {
    auto up = [](char ch) { return (ch >= 'a' && ch <= 'z') ? static_cast<char>(ch - 32) : ch; };
    uplo = up(uplo);
    trans = up(trans);
    diag = up(diag);
    blasint info = 0;
    if (incx == 0) info = 8;
    if (lda < std::max(1, n)) info = 6;
    if (n < 0) info = 4;
    if (!(diag == 'U' || diag == 'N')) info = 3;
    if (!(trans == 'N' || trans == 'T' || trans == 'R' || trans == 'C')) info = 2;
    if (!(uplo == 'U' || uplo == 'L')) info = 1;
    if (info) {
        xerbla("DTRMV ", info);
        return;
    }
    if (n == 0) return;
    if (!(uplo == 'U' && trans == 'N' && diag == 'N')) {
        throw std::runtime_error("DTRMV other than U/N/N is outside the supported domain");
    }
    if (incx < 0) x -= static_cast<blaslong>(n - 1) * incx;
    std::vector<double> buffer;
    double* B = x;
    if (incx != 1) {
        buffer.resize(static_cast<std::size_t>(n));
        dcopy_k(n, x, incx, buffer.data(), 1);
        B = buffer.data();
    }
    const blaslong m = n;
    for (blaslong is = 0; is < m; is += kDtbEntries) {
        const blaslong min_i = std::min(m - is, kDtbEntries);
        if (is > 0) dgemv_n_k(is, min_i, 1.0, a + is * lda, lda, B + is, 1, B, 1);
        for (blaslong i = 0; i < min_i; ++i) {
            const double* AA = a + is + (i + is) * lda;
            double* BB = B + is;
            if (i > 0) daxpy_k(i, BB[i], AA, 1, BB, 1);
            BB[i] *= AA[i];
        }
    }
    if (incx != 1) dcopy_k(n, B, 1, x, incx);
}

}  // namespace detail
}  // namespace tnx_ob033
