// LAPACK paths of OpenBLAS 0.3.33 (Cooperlake/SkylakeX, one thread):
//   DGESV  = interface/lapack/gesv.c -> lapack/getrf/getrf_single.c
//            (recursive, REAL_GEMM_R = GEMM_R - max(P, Q) column blocks),
//            lapack/getf2/getf2_k.c, LASWP_PLUS, kernel/generic
//            trsm_kernel_LT.c / trsm_kernel_LN.c (16 x 2 tiles), the GEMM
//            kernel, lapack/getrs/getrs_single.c (TRSV_NLU/NUN for one
//            right-hand side, driver/level3/trsm_L.c otherwise).
//   DLANGE = lapack-netlib/SRC/dlange.f + dlassq.f90 (LAPACK 3.12.0).
//   DGECON = lapack-netlib/SRC/dgecon.f, dlacn2.f, dlatrs.f, drscl.f
//            (LAPACK 3.12.0 as shipped in OpenBLAS 0.3.33; drscl calls the
//            no-op DLABAD) with the OpenBLAS level-1/2 kernels.
// The Fortran is compiled by gfortran for generic x86-64 (no FMA in the
// library's dgecon_, dlatrs_, dlacn2_, drscl_, dlange_, dlassq_ and in the
// getrf/getrs/trsv drivers); the generic trsm kernels are compiled with
// -march=cooperlake and fuse c -= b*a into fma(-b, a, c). Compile with
// -ffp-contract=off.
//
// The trsm off-diagonal products and the solves are evaluated for all
// right-hand-side columns of a call at once: each column receives exactly
// the operations of the library in the library's order (columns never
// interact), only the loop nest over independent columns differs.
// With several workers (detail::WorkerScope, set by tnx_ob033::dgesv_threads)
// the GETRF trailing updates run by row blocks, its TRSM by column ranges and
// GETRS by ranges of whole 12-column tiles of the right-hand side, so each
// element still receives the operations of the one-thread library.
//
// Ported from OpenBLAS 0.3.33 (BSD-3-Clause, The OpenBLAS Project; GotoBLAS
// files BSD, The University of Texas at Austin) and LAPACK 3.12.0 (modified
// BSD, Univ. of Tennessee, Univ. of California Berkeley, Univ. of Colorado
// Denver). See THIRD_PARTY_NOTICES.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <utility>
#include <vector>

#include "ob033_internal.h"

namespace tnx_ob033 {
namespace detail {

namespace {

// --------------------------------------------------------------- LASWP
// LASWP_PLUS over columns [col0, col0 + ncols): rows k <-> ipiv[k] - 1 for
// k = k1 - 1 .. k2 - 1 (one-based k1..k2), ascending.
void laswp_plus(double* a, blaslong lda, blaslong col0, blaslong ncols, blaslong k1, blaslong k2,
                const blasint* ipiv) {
    for (blaslong j = col0; j < col0 + ncols; ++j) {
        double* aj = a + j * lda;
        for (blaslong k = k1 - 1; k <= k2 - 1; ++k) {
            const blaslong p = ipiv[k] - 1;
            if (p != k) std::swap(aj[k], aj[p]);
        }
    }
}

// -------------------------------------------------------- TRSM kernels
// TRSM_KERNEL_LT: forward solve of rows [row0, row0 + mrows) of X (columns
// [col0, col0 + ncols)) with the lower block T[base.., base..] whose solved
// rows start at base; tiles of 16 rows, then 8, 4, 2, 1 (bits of mrows).
// unit: packed diagonal ONE; otherwise inv[i] = ONE / T(i, i).
void trsm_kernel_lt(const double* t, blaslong ldt, double* x, blaslong ldx, blaslong base,
                    blaslong row0, blaslong mrows, blaslong col0, blaslong ncols, bool unit,
                    const double* inv) {
    if (mrows <= 0 || ncols <= 0) return;
    const KernelTable& kt = kernels();
    double* xc = x + col0 * ldx;
    blaslong r = row0;
    auto tile = [&](blaslong h) {
        if (r > base)
            kt.chain(h, ncols, r - base, -1.0, 0.0, kStoreFma, t + r + base * ldt, ldt,
                     xc + base, ldx, xc + r, ldx);
        kt.trsm_solve_lt(h, ncols, t + r + r * ldt, ldt, xc + r, ldx, unit ? 1 : 0,
                         unit ? nullptr : inv + r);
        r += h;
    };
    while (row0 + mrows - r >= 16) tile(16);
    for (blaslong h : {8, 4, 2, 1})
        if (mrows & h) tile(h);
}

// TRSM_KERNEL_LN: backward solve of rows [row0, row0 + mrows) with the upper
// block T[base, base + L); remainder tiles (1, 2, 4, 8) at the bottom first,
// then 16-row tiles upwards.
void trsm_kernel_ln(const double* t, blaslong ldt, double* x, blaslong ldx, blaslong base,
                    blaslong L, blaslong row0, blaslong mrows, blaslong col0, blaslong ncols,
                    const double* inv) {
    if (mrows <= 0 || ncols <= 0) return;
    const KernelTable& kt = kernels();
    double* xc = x + col0 * ldx;
    blaslong kk = mrows + (row0 - base);
    auto tile = [&](blaslong top_local, blaslong h) {
        const blaslong top = row0 + top_local;
        if (L - kk > 0)
            kt.chain(h, ncols, L - kk, -1.0, 0.0, kStoreFma, t + top + (base + kk) * ldt, ldt,
                     xc + base + kk, ldx, xc + top, ldx);
        kt.trsm_solve_ln(h, ncols, t + top + top * ldt, ldt, xc + top, ldx, inv + top);
        kk -= h;
    };
    for (blaslong h = 1; h < 16; h *= 2)
        if (mrows & h) tile((mrows & ~(h - 1)) - h, h);
    for (blaslong top = (mrows & ~blaslong{15}) - 16; top >= 0; top -= 16) tile(top, 16);
}

// ----------------------------------------------------------------- GETF2
// getf2_k on columns [offset, offset + n), rows [offset, M) of a.
blasint getf2(double* a, blaslong lda, blaslong M, blaslong offset, blaslong n, blasint* ipiv) {
    const blaslong m = M - offset;
    double* ap = a + offset * (lda + 1);  // panel origin
    blasint info = 0;
    for (blaslong j = 0; j < n; ++j) {
        double* b = ap + j * lda;
        const blaslong len = std::min(j, m);
        for (blaslong i = 0; i < len; ++i) {
            const blaslong ip = ipiv[i + offset] - 1 - offset;
            if (ip != i) std::swap(b[i], b[ip]);
        }
        for (blaslong i = 1; i < len; ++i) b[i] = b[i] - ddot_k(i, ap + i, lda, b, 1);
        if (j < m) {
            dgemv_n_k(m - j, j, -1.0, ap + j, lda, b, 1, b + j, 1);
            blaslong jp = j + idamax_k(m - j, b + j, 1);
            if (jp > m) jp = m;
            ipiv[j + offset] = static_cast<blasint>(jp + offset);
            jp--;
            double temp1 = b[jp];
            if (temp1 != 0.0) {
                if (std::fabs(temp1) >= DBL_MIN) {
                    temp1 = 1.0 / temp1;
                    if (jp != j)
                        for (blaslong c = 0; c <= j; ++c) std::swap(ap[j + c * lda], ap[jp + c * lda]);
                    if (j + 1 < m) dscal_k(m - j - 1, temp1, b + j + 1, 1, 0);
                }
            } else {
                if (!info) info = static_cast<blasint>(j + 1);
            }
        }
    }
    return info;
}

// ----------------------------------------------------------------- GETRF
// getrf_single on columns [offset, offset + n), rows [offset, M); returns
// info relative to offset (first exactly zero pivot, one-based).
blasint getrf(double* a, blaslong lda, blaslong M, blaslong offset, blaslong n, blasint* ipiv) {
    const blaslong m = M - offset;
    if (m <= 0 || n <= 0) return 0;
    const blaslong mn = std::min(m, n);
    blaslong blocking = ((mn / 2 + kUnrollN - 1) / kUnrollN) * kUnrollN;
    if (blocking > gemm_q()) blocking = gemm_q();
    if (blocking <= kUnrollN * 2) return getf2(a, lda, M, offset, n, ipiv);
    const blaslong real_gemm_r = gemm_r() - std::max(gemm_p(), gemm_q());
    blasint info = 0;
    for (blaslong j = 0; j < mn; j += blocking) {
        const blaslong jb = std::min(mn - j, blocking);
        const blasint iinfo = getrf(a, lda, M, offset + j, jb, ipiv);
        if (iinfo && !info) info = static_cast<blasint>(iinfo + j);
        if (j + jb < n) {
            const blaslong base = offset + j;  // absolute row/column of the diagonal block
            for (blaslong js = j + jb; js < n; js += real_gemm_r) {
                const blaslong jmin = std::min(n - js, real_gemm_r);
                // LASWP and the TRSM of each 2-column chunk only touch that
                // chunk, so all chunks of the block are handled together.
                laswp_plus(a, lda, offset + js, jmin, j + offset + 1, j + jb + offset, ipiv);
                // The TRSM of each column and the update of each row block are
                // independent: with several workers, column ranges and row
                // blocks are spread over them (the same operations per element).
                parallel_ranges(jmin, 16, [&](blaslong c0, blaslong c1) {
                    for (blaslong jc = 0; jc < jb; jc += gemm_p()) {
                        const blaslong jcmin = std::min(jb - jc, gemm_p());
                        trsm_kernel_lt(a, lda, a, lda, base, base + jc, jcmin, offset + js + c0, c1 - c0,
                                       true, nullptr);
                    }
                });
                const blaslong first_is = j + jb;
                const blaslong blocks = m > first_is ? (m - first_is + gemm_p() - 1) / gemm_p() : 0;
                parallel_ranges(blocks, 1, [&](blaslong b0, blaslong b1) {
                    for (blaslong block = b0; block < b1; ++block) {
                        const blaslong is = first_is + block * gemm_p();
                        const blaslong imin = std::min(m - is, gemm_p());
                        gemm_kernel(imin, jmin, jb, -1.0, a + (offset + is) + base * lda, lda,
                                    a + base + (offset + js) * lda, lda,
                                    a + (offset + is) + (offset + js) * lda, lda);
                    }
                });
            }
        }
    }
    for (blaslong j = 0; j < mn; j += blocking) {
        const blaslong jb = std::min(mn - j, blocking);
        laswp_plus(a, lda, offset + j, jb, j + jb + offset + 1, mn + offset, ipiv);
    }
    return info;
}

// ------------------------------------------------------------ TRSM_L.c
// TRSM_LNLU: L X = B, L unit lower (n x n), B n x nrhs.
void trsm_lnlu(const double* a, blaslong lda, double* b, blaslong ldb, blaslong m,
               blaslong nrhs) {
    for (blaslong js = 0; js < nrhs; js += gemm_r()) {
        const blaslong min_j = std::min(nrhs - js, gemm_r());
        for (blaslong ls = 0; ls < m; ls += gemm_q()) {
            const blaslong min_l = std::min(m - ls, gemm_q());
            const blaslong min_i = std::min(min_l, gemm_p());
            trsm_kernel_lt(a, lda, b, ldb, ls, ls, min_i, js, min_j, true, nullptr);
            for (blaslong is = ls + min_i; is < ls + min_l; is += gemm_p()) {
                const blaslong mi = std::min(ls + min_l - is, gemm_p());
                trsm_kernel_lt(a, lda, b, ldb, ls, is, mi, js, min_j, true, nullptr);
            }
            for (blaslong is = ls + min_l; is < m; is += gemm_p()) {
                const blaslong mi = std::min(m - is, gemm_p());
                gemm_kernel(mi, min_j, min_l, -1.0, a + is + ls * lda, lda, b + ls + js * ldb, ldb,
                            b + is + js * ldb, ldb);
            }
        }
    }
}

// TRSM_LNUN: U X = B, U non-unit upper; inv[i] = 1 / U(i, i).
void trsm_lnun(const double* a, blaslong lda, double* b, blaslong ldb, blaslong m, blaslong nrhs) {
    std::vector<double> inv(static_cast<std::size_t>(m));
    for (blaslong i = 0; i < m; ++i) inv[static_cast<std::size_t>(i)] = 1.0 / a[i + i * lda];
    for (blaslong js = 0; js < nrhs; js += gemm_r()) {
        const blaslong min_j = std::min(nrhs - js, gemm_r());
        for (blaslong ls = m; ls > 0; ls -= gemm_q()) {
            const blaslong min_l = std::min(ls, gemm_q());
            const blaslong base = ls - min_l;
            blaslong start_is = base;
            while (start_is + gemm_p() < ls) start_is += gemm_p();
            const blaslong min_i = std::min(ls - start_is, gemm_p());
            trsm_kernel_ln(a, lda, b, ldb, base, min_l, start_is, min_i, js, min_j, inv.data());
            for (blaslong is = start_is - gemm_p(); is >= base; is -= gemm_p()) {
                const blaslong mi = std::min(ls - is, gemm_p());
                trsm_kernel_ln(a, lda, b, ldb, base, min_l, is, mi, js, min_j, inv.data());
            }
            for (blaslong is = 0; is < base; is += gemm_p()) {
                const blaslong mi = std::min(base - is, gemm_p());
                gemm_kernel(mi, min_j, min_l, -1.0, a + is + base * lda, lda, b + base + js * ldb,
                            ldb, b + is + js * ldb, ldb);
            }
        }
    }
}

}  // namespace

// ------------------------------------------------------------------ GESV
blasint dgesv_native(blasint n, blasint nrhs, double* a, blasint lda, blasint* ipiv, double* b,
                     blasint ldb) {
    const blasint info = getrf(a, lda, n, 0, n, ipiv);
    if (info == 0 && nrhs > 0) {
        laswp_plus(b, ldb, 0, nrhs, 1, n, ipiv);
        if (nrhs == 1) {
            dtrsv_nlu(n, a, lda, b, 1);
            dtrsv_nun(n, a, lda, b, 1);
        } else if (workers() > 1 && nrhs <= gemm_r() && nrhs >= 24) {
            // Right-hand-side columns never interact. Ranges of whole 12-column
            // tiles (the last range takes the rest) keep every column in the tile
            // class it has in the full call (gemm_kernel: columns below
            // 12 * floor(nrhs / 12)), so each column gets the same operations.
            const blaslong tiles = (nrhs + 11) / 12;
            parallel_ranges(tiles, 2, [&](blaslong t0, blaslong t1) {
                const blaslong c0 = t0 * 12, c1 = std::min<blaslong>(nrhs, t1 * 12);
                trsm_lnlu(a, lda, b + c0 * ldb, ldb, n, c1 - c0);
                trsm_lnun(a, lda, b + c0 * ldb, ldb, n, c1 - c0);
            });
        } else {
            trsm_lnlu(a, lda, b, ldb, n, nrhs);
            trsm_lnun(a, lda, b, ldb, n, nrhs);
        }
    }
    return info;
}

// ===================================================== zero-skipping GESV
// dgesv_native without the products that have an exactly zero factor, for the sparse
// systems of SimplePPT (a tree Laplacian plus a diagonal, whose LU factors keep a few
// non-zeros per row). Every element gets the operations of dgesv_native over its terms
// with non-zero factors, in their order and with the same partial sums: the FMA chain of
// each K panel, the two or four partial sums of the 4-, 2- and 1-row tiles of the GEMM
// kernel, the TRSM solves and their stores. A skipped term adds +0 or -0 to its partial
// sum, which changes at most the sign of a zero, and such a sign reaches no non-zero
// value (zeros are not divided by and are compared only by magnitude), so every non-zero
// value, the pivots and info equal those of dgesv_native; zeros may differ in sign. The
// replay is used only when every value it gives is finite (an infinite or NaN value of
// dgesv_native would show here too). GETF2 (O(rows x panel width) per panel) and the row
// swaps run as in dgesv_native. The blocks of U12 and of the right-hand side are solved
// in row-major copies, one row of all columns at a time (the per-element operations do not
// depend on the layout). The work is counted; past `limit` the replay stops.
namespace {

struct ZeroSkip {
    std::int64_t work = 0, limit = 0;
    bool over() const { return work > limit; }
    std::vector<double> acc[4];            // per-column partial sums of one row
    std::vector<blaslong> touched;         // their columns
    std::vector<char> mark;
};

// x = x + y (elementwise, n values).
inline void add_rows(blaslong n, const double* y, double* x) {
    for (blaslong j = 0; j < n; ++j) x[j] = x[j] + y[j];
}

// Row-major copy of the rows x cols column-major block s (dst row i at d + i * ldd), and
// back; 32 x 32 tiles.
void to_rows(const double* s, blaslong lds, blaslong rows, blaslong cols, double* d, blaslong ldd) {
    for (blaslong j0 = 0; j0 < cols; j0 += 32)
        for (blaslong i0 = 0; i0 < rows; i0 += 32)
            for (blaslong j = j0; j < std::min(cols, j0 + 32); ++j)
                for (blaslong i = i0; i < std::min(rows, i0 + 32); ++i) d[i * ldd + j] = s[i + j * lds];
}
void from_rows(const double* d, blaslong ldd, blaslong rows, blaslong cols, double* s, blaslong lds) {
    for (blaslong j0 = 0; j0 < cols; j0 += 32)
        for (blaslong i0 = 0; i0 < rows; i0 += 32)
            for (blaslong j = j0; j < std::min(cols, j0 + 32); ++j)
                for (blaslong i = i0; i < std::min(rows, i0 + 32); ++i) s[i + j * lds] = d[i * ldd + j];
}

// TRSM of a block of rows held row-major (row q of the block at r + q * ldr), with the
// triangle t of a (column-major) whose solved rows start at `base`: the tiles of
// trsm_kernel_lt (16-row tiles from row0, then 8, 4, 2, 1) or trsm_kernel_ln (remainder
// tiles at the bottom first, then 16-row tiles upwards). Rows of the block are absolute
// rows minus `first`. lower: unit lower forward solve; otherwise upper with inv.
void trsm_rows_lt(const double* t, blaslong ldt, double* r, blaslong ldr, blaslong first, blaslong base,
                  blaslong row0, blaslong mrows, blaslong ncols, ZeroSkip& z) {
    const KernelTable& kt = kernels();
    std::vector<double>& acc = z.acc[0];
    std::vector<double>& neg = z.acc[1];
    acc.resize(static_cast<std::size_t>(ncols));
    neg.resize(static_cast<std::size_t>(ncols));
    blaslong row = row0;
    auto tile = [&](blaslong h) {
        for (blaslong i = row; i < row + h; ++i) {
            // kt.chain over l in [base, row): acc = fma chain of t(i, l) * x(l, :) from +0
            bool any = false;
            for (blaslong l = base; l < row; ++l) {
                const double v = t[i + l * ldt];
                if (v == 0.0) continue;
                if (!any) std::fill(acc.begin(), acc.end(), 0.0);
                any = true;
                kt.axpy(ncols, v, r + (l - first) * ldr, acc.data());
                z.work += ncols;
            }
            if (any) kt.axpy(ncols, -1.0, acc.data(), r + (i - first) * ldr);   // fma(acc, -1, x)
            z.work += row - base;
        }
        // solve(): x(q, :) = fma(-x(i, :), t(q, i), x(q, :)) for the later rows q of the tile
        for (blaslong i = row; i < row + h; ++i) {
            bool negated = false;
            for (blaslong q = i + 1; q < row + h; ++q) {
                const double v = t[q + i * ldt];
                if (v == 0.0) continue;
                if (!negated) {
                    const double* xi = r + (i - first) * ldr;
                    for (blaslong j = 0; j < ncols; ++j) neg[static_cast<std::size_t>(j)] = -xi[j];
                    negated = true;
                }
                kt.axpy(ncols, v, neg.data(), r + (q - first) * ldr);
                z.work += ncols;
            }
        }
        row += h;
    };
    while (row0 + mrows - row >= 16) tile(16);
    for (blaslong h : {8, 4, 2, 1})
        if (mrows & h) tile(h);
}

void trsm_rows_ln(const double* t, blaslong ldt, double* r, blaslong ldr, blaslong base, blaslong L,
                  blaslong row0, blaslong mrows, blaslong ncols, const double* inv, ZeroSkip& z) {
    const KernelTable& kt = kernels();
    std::vector<double>& acc = z.acc[0];
    std::vector<double>& neg = z.acc[1];
    acc.resize(static_cast<std::size_t>(ncols));
    neg.resize(static_cast<std::size_t>(ncols));
    blaslong kk = mrows + (row0 - base);
    auto tile = [&](blaslong top_local, blaslong h) {
        const blaslong top = row0 + top_local;
        for (blaslong i = top; i < top + h; ++i) {
            bool any = false;
            for (blaslong l = base + kk; l < base + L; ++l) {
                const double v = t[i + l * ldt];
                if (v == 0.0) continue;
                if (!any) std::fill(acc.begin(), acc.end(), 0.0);
                any = true;
                kt.axpy(ncols, v, r + l * ldr, acc.data());
                z.work += ncols;
            }
            if (any) kt.axpy(ncols, -1.0, acc.data(), r + i * ldr);
            z.work += L - kk;
        }
        for (blaslong i = top + h - 1; i >= top; --i) {
            double* xi = r + i * ldr;
            const double s = inv[i];
            for (blaslong j = 0; j < ncols; ++j) xi[j] = xi[j] * s;
            bool negated = false;
            for (blaslong q = top; q < i; ++q) {
                const double v = t[q + i * ldt];
                if (v == 0.0) continue;
                if (!negated) {
                    for (blaslong j = 0; j < ncols; ++j) neg[static_cast<std::size_t>(j)] = -xi[j];
                    negated = true;
                }
                kt.axpy(ncols, v, neg.data(), r + q * ldr);
                z.work += ncols;
            }
            z.work += ncols;
        }
        kk -= h;
    };
    for (blaslong h = 1; h < 16; h *= 2)
        if (mrows & h) tile((mrows & ~(h - 1)) - h, h);
    for (blaslong top = (mrows & ~blaslong{15}) - 16; top >= 0; top -= 16) tile(top, 16);
}

// gemm_kernel(m, n, k, -1, A, B, C) on rows held row-major: C row i (at c + i * ldc) gets,
// over the terms l with A(i, l) != 0 (A column-major, rows i < m, columns l < k), the
// partial sums of the kernel (rows below m & ~7 and columns from 12 * floor(n / 12): one
// FMA chain; the other rows: lanes_accumulate with 2 (4-row tile) or 4 partial sums),
// then C = fma(acc, -1, C).
void gemm_rows(blaslong m, blaslong n, blaslong k, const double* a, blaslong lda, const double* b, blaslong ldb,
               double* c, blaslong ldc, blaslong first_col, blaslong call_cols, ZeroSkip& z) {
    // Columns [0, n) of this call are columns [first_col, first_col + n) of a kernel call
    // of call_cols columns, whose 12-column tiles end at 12 * floor(call_cols / 12).
    const KernelTable& kt = kernels();
    for (auto& v : z.acc) v.resize(static_cast<std::size_t>(n));
    const blaslong rs = m & ~blaslong{7};
    const blaslong n12 = std::max<blaslong>(0, std::min(n, (call_cols / 12) * 12 - first_col));
    std::vector<blaslong> ls;
    std::vector<double> vs;
    for (blaslong i = 0; i < m; ++i) {
        ls.clear();
        vs.clear();
        for (blaslong l = 0; l < k; ++l)
            if (a[i + l * lda] != 0.0) {
                ls.push_back(l);
                vs.push_back(a[i + l * lda]);
            }
        z.work += k;
        if (ls.empty()) continue;
        double* ci = c + i * ldc;
        const blaslong chain_from = i < rs ? 0 : n12;   // columns of one FMA chain
        if (chain_from < n) {
            double* acc = z.acc[0].data();
            std::fill(acc + chain_from, acc + n, 0.0);
            for (std::size_t q = 0; q < ls.size(); ++q)
                kt.axpy(n - chain_from, vs[q], b + ls[q] * ldb + chain_from, acc + chain_from);
            kt.axpy(n - chain_from, -1.0, acc + chain_from, ci + chain_from);
        }
        if (chain_from > 0) {
            const int lanes = ((m & 4) && i < rs + 4) ? 2 : 4;
            const blaslong grouped = k / lanes * lanes;
            for (int q = 0; q < lanes; ++q) std::fill(z.acc[q].begin(), z.acc[q].begin() + n12, 0.0);
            std::size_t q = 0;
            for (; q < ls.size() && ls[q] < grouped; ++q)
                kt.axpy(n12, vs[q], b + ls[q] * ldb, z.acc[static_cast<std::size_t>(ls[q] % lanes)].data());
            add_rows(n12, z.acc[1].data(), z.acc[0].data());
            if (lanes == 4) {
                add_rows(n12, z.acc[3].data(), z.acc[2].data());
                add_rows(n12, z.acc[2].data(), z.acc[0].data());
            }
            for (; q < ls.size(); ++q) kt.axpy(n12, vs[q], b + ls[q] * ldb, z.acc[0].data());
            kt.axpy(n12, -1.0, z.acc[0].data(), ci);
        }
        z.work += static_cast<std::int64_t>(ls.size()) * n;
    }
}

// The trailing update of getrf, A22 -= L21 U12, by the GEMM kernel on row blocks of
// gemm_p rows, over the products of non-zero entries: U12 is given by its row lists.
void gemm_trailing(blaslong m, blaslong n, blaslong k, const double* a, blaslong lda,
                   const std::vector<std::vector<blaslong>>& ucols, const std::vector<std::vector<double>>& uvals,
                   double* c, blaslong ldc, ZeroSkip& z) {
    const blaslong rs = m & ~blaslong{7};
    const blaslong n12 = (n / 12) * 12;
    for (auto& v : z.acc) v.assign(static_cast<std::size_t>(n), 0.0);
    z.mark.assign(static_cast<std::size_t>(n), 0);
    std::vector<std::vector<std::pair<blaslong, double>>> rows(static_cast<std::size_t>(m));
    for (blaslong l = 0; l < k; ++l) {
        if (ucols[static_cast<std::size_t>(l)].empty()) continue;
        const double* al = a + l * lda;
        for (blaslong i = 0; i < m; ++i)
            if (al[i] != 0.0) rows[static_cast<std::size_t>(i)].push_back({l, al[i]});
    }
    z.work += m * k;
    for (blaslong i = 0; i < m; ++i) {
        const auto& terms = rows[static_cast<std::size_t>(i)];
        if (terms.empty()) continue;
        const int lanes = i < rs ? 1 : (((m & 4) && i < rs + 4) ? 2 : 4);
        const blaslong grouped = lanes > 1 ? k / lanes * lanes : k;
        z.touched.clear();
        bool merged = false;
        auto merge = [&]() {
            for (const blaslong j : z.touched)
                if (j < n12 && lanes > 1) {
                    std::size_t u = static_cast<std::size_t>(j);
                    z.acc[0][u] = z.acc[0][u] + z.acc[1][u];
                    if (lanes == 4) {
                        z.acc[2][u] = z.acc[2][u] + z.acc[3][u];
                        z.acc[0][u] = z.acc[0][u] + z.acc[2][u];
                    }
                }
            merged = true;
        };
        for (const auto& term : terms) {
            const blaslong l = term.first;
            const double v = term.second;
            if (lanes > 1 && !merged && l >= grouped) merge();
            const auto& js = ucols[static_cast<std::size_t>(l)];
            const auto& us = uvals[static_cast<std::size_t>(l)];
            for (std::size_t q = 0; q < js.size(); ++q) {
                const blaslong j = js[q];
                const std::size_t u = static_cast<std::size_t>(j);
                if (!z.mark[u]) {
                    z.mark[u] = 1;
                    z.touched.push_back(j);
                }
                const int lane = (lanes == 1 || j >= n12 || merged) ? 0 : static_cast<int>(l % lanes);
                z.acc[static_cast<std::size_t>(lane)][u] = std::fma(v, us[q], z.acc[static_cast<std::size_t>(lane)][u]);
            }
            z.work += static_cast<std::int64_t>(js.size());
        }
        if (lanes > 1 && !merged) merge();
        double* ci = c + i;
        for (const blaslong j : z.touched) {
            const std::size_t u = static_cast<std::size_t>(j);
            ci[j * ldc] = std::fma(z.acc[0][u], -1.0, ci[j * ldc]);
            for (auto& v : z.acc) v[u] = 0.0;
            z.mark[u] = 0;
        }
    }
}

// getrf over the non-zero terms: the recursion, panels, swaps and GETF2 of getrf; the
// TRSM of U12 in a row-major copy, the trailing update by enumerated products.
blasint getrf_zero_skipping(double* a, blaslong lda, blaslong M, blaslong offset, blaslong n, blasint* ipiv,
                            ZeroSkip& z) {
    const blaslong m = M - offset;
    if (m <= 0 || n <= 0) return 0;
    const blaslong mn = std::min(m, n);
    blaslong blocking = ((mn / 2 + kUnrollN - 1) / kUnrollN) * kUnrollN;
    if (blocking > gemm_q()) blocking = gemm_q();
    if (blocking <= kUnrollN * 2) {
        z.work += m * n;
        return getf2(a, lda, M, offset, n, ipiv);
    }
    const blaslong real_gemm_r = gemm_r() - std::max(gemm_p(), gemm_q());
    blasint info = 0;
    std::vector<double> rowmajor;
    for (blaslong j = 0; j < mn; j += blocking) {
        const blaslong jb = std::min(mn - j, blocking);
        const blasint iinfo = getrf_zero_skipping(a, lda, M, offset + j, jb, ipiv, z);
        if (z.over()) return info;
        if (iinfo && !info) info = static_cast<blasint>(iinfo + j);
        if (j + jb < n) {
            const blaslong base = offset + j;
            for (blaslong js = j + jb; js < n; js += real_gemm_r) {
                const blaslong jmin = std::min(n - js, real_gemm_r);
                const blaslong c0 = offset + js;
                laswp_plus(a, lda, c0, jmin, j + offset + 1, j + jb + offset, ipiv);
                // U12 rows [base, base + jb) of columns [c0, c0 + jmin), row-major.
                rowmajor.resize(static_cast<std::size_t>(jb * jmin));
                to_rows(a + base + c0 * lda, lda, jb, jmin, rowmajor.data(), jmin);
                z.work += 2 * jb * jmin;
                for (blaslong jc = 0; jc < jb; jc += gemm_p()) {
                    const blaslong jcmin = std::min(jb - jc, gemm_p());
                    trsm_rows_lt(a, lda, rowmajor.data(), jmin, base, base, base + jc, jcmin, jmin, z);
                }
                std::vector<std::vector<blaslong>> ucols(static_cast<std::size_t>(jb));
                std::vector<std::vector<double>> uvals(static_cast<std::size_t>(jb));
                for (blaslong i = 0; i < jb; ++i) {
                    const double* ri = rowmajor.data() + i * jmin;
                    for (blaslong col = 0; col < jmin; ++col)
                        if (ri[col] != 0.0) {
                            ucols[static_cast<std::size_t>(i)].push_back(col);
                            uvals[static_cast<std::size_t>(i)].push_back(ri[col]);
                        }
                }
                from_rows(rowmajor.data(), jmin, jb, jmin, a + base + c0 * lda, lda);
                for (blaslong is = j + jb; is < m; is += gemm_p()) {
                    const blaslong imin = std::min(m - is, gemm_p());
                    gemm_trailing(imin, jmin, jb, a + (offset + is) + base * lda, lda, ucols, uvals,
                                  a + (offset + is) + c0 * lda, lda, z);
                    if (z.over()) return info;
                }
            }
        }
    }
    for (blaslong j = 0; j < mn; j += blocking) {
        const blaslong jb = std::min(mn - j, blocking);
        laswp_plus(a, lda, offset + j, jb, j + jb + offset + 1, mn + offset, ipiv);
    }
    return info;
}

// TRSM_LNLU and TRSM_LNUN (driver/level3/trsm_L.c) on a row-major right-hand side x
// (row i at x + i * ldx, columns [0, nrhs)).
void trsm_lnlu_rows(const double* a, blaslong lda, double* x, blaslong ldx, blaslong m, blaslong nrhs,
                    blaslong first_col, blaslong call_cols, ZeroSkip& z) {
    // nrhs columns of a call of call_cols <= GEMM_R columns, starting at column first_col.
    {
        const blaslong js = 0, min_j = nrhs;
        double* xs = x + js;
        for (blaslong ls = 0; ls < m; ls += gemm_q()) {
            const blaslong min_l = std::min(m - ls, gemm_q());
            const blaslong min_i = std::min(min_l, gemm_p());
            trsm_rows_lt(a, lda, xs, ldx, 0, ls, ls, min_i, min_j, z);
            for (blaslong is = ls + min_i; is < ls + min_l; is += gemm_p()) {
                const blaslong mi = std::min(ls + min_l - is, gemm_p());
                trsm_rows_lt(a, lda, xs, ldx, 0, ls, is, mi, min_j, z);
            }
            for (blaslong is = ls + min_l; is < m; is += gemm_p()) {
                const blaslong mi = std::min(m - is, gemm_p());
                gemm_rows(mi, min_j, min_l, a + is + ls * lda, lda, xs + ls * ldx, ldx, xs + is * ldx, ldx, first_col,
                          call_cols, z);
            }
        }
    }
}

void trsm_lnun_rows(const double* a, blaslong lda, double* x, blaslong ldx, blaslong m, blaslong nrhs,
                    const double* inv, blaslong first_col, blaslong call_cols, ZeroSkip& z) {
    {
        const blaslong js = 0, min_j = nrhs;
        double* xs = x + js;
        for (blaslong ls = m; ls > 0; ls -= gemm_q()) {
            const blaslong min_l = std::min(ls, gemm_q());
            const blaslong base = ls - min_l;
            blaslong start_is = base;
            while (start_is + gemm_p() < ls) start_is += gemm_p();
            const blaslong min_i = std::min(ls - start_is, gemm_p());
            trsm_rows_ln(a, lda, xs, ldx, base, min_l, start_is, min_i, min_j, inv, z);
            for (blaslong is = start_is - gemm_p(); is >= base; is -= gemm_p()) {
                const blaslong mi = std::min(ls - is, gemm_p());
                trsm_rows_ln(a, lda, xs, ldx, base, min_l, is, mi, min_j, inv, z);
            }
            for (blaslong is = 0; is < base; is += gemm_p()) {
                const blaslong mi = std::min(base - is, gemm_p());
                gemm_rows(mi, min_j, min_l, a + is + base * lda, lda, xs + base * ldx, ldx, xs + is * ldx, ldx,
                          first_col, call_cols, z);
            }
            if (z.over()) return;
        }
    }
}

bool all_finite_matrix(const double* a, blaslong lda, blaslong rows, blaslong cols) {
    for (blaslong j = 0; j < cols; ++j)
        for (blaslong i = 0; i < rows; ++i)
            if (!(std::fabs(a[i + j * lda]) <= DBL_MAX)) return false;
    return true;
}

}  // namespace

bool dgesv_zero_skipping_native(blasint n, blasint nrhs, double* a, blasint lda, blasint* ipiv, double* b,
                                blasint ldb, std::int64_t limit, blasint* info) {
    ZeroSkip z;
    z.limit = limit;
    *info = getrf_zero_skipping(a, lda, n, 0, n, ipiv, z);
    if (z.over()) return false;
    if (*info == 0 && nrhs > 0) {
        laswp_plus(b, ldb, 0, nrhs, 1, n, ipiv);
        if (nrhs == 1) {
            dtrsv_nlu(n, a, lda, b, 1);
            dtrsv_nun(n, a, lda, b, 1);
        } else {
            // Work of the solves: one row of the right-hand side per non-zero of L and U.
            std::vector<std::int64_t> column_nonzeros(static_cast<std::size_t>(n), 0);
            parallel_ranges(n, 256, [&](blaslong j0, blaslong j1) {
                for (blaslong j = j0; j < j1; ++j) {
                    std::int64_t count = 0;
                    for (blaslong i = 0; i < n; ++i) count += (i != j && a[i + j * lda] != 0.0);
                    column_nonzeros[static_cast<std::size_t>(j)] = count;
                }
            });
            std::int64_t nonzeros = 0;
            for (const std::int64_t count : column_nonzeros) nonzeros += count;
            if (z.work + 2 * (nonzeros + n) * static_cast<std::int64_t>(nrhs) > z.limit) return false;
            std::vector<double> inv(static_cast<std::size_t>(n));
            for (blaslong i = 0; i < n; ++i) inv[static_cast<std::size_t>(i)] = 1.0 / a[i + i * lda];
            // The right-hand side row-major (row i of all columns contiguous), by ranges of
            // columns on the workers: the columns of a call never interact, and each keeps
            // its place in the GEMM_R chunks and 12-column tiles of the one-call solve.
            std::vector<double> x(static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs));
            parallel_ranges(nrhs, 64, [&](blaslong c0, blaslong c1) {
                to_rows(b + c0 * ldb, ldb, n, c1 - c0, x.data() + c0, nrhs);
                ZeroSkip w;
                w.limit = INT64_MAX;
                for (blaslong js = (c0 / gemm_r()) * gemm_r(); js < c1; js += gemm_r()) {
                    const blaslong call_cols = std::min<blaslong>(nrhs - js, gemm_r());
                    const blaslong r0 = std::max(c0, js), r1 = std::min(c1, js + call_cols);
                    trsm_lnlu_rows(a, lda, x.data() + r0, nrhs, n, r1 - r0, r0 - js, call_cols, w);
                    trsm_lnun_rows(a, lda, x.data() + r0, nrhs, n, r1 - r0, inv.data(), r0 - js, call_cols, w);
                }
                from_rows(x.data() + c0, nrhs, n, c1 - c0, b + c0 * ldb, ldb);
            });
        }
    }
    return all_finite_matrix(a, lda, n, n) && (*info != 0 || all_finite_matrix(b, ldb, n, nrhs));
}

// ================================================================ DLANGE
namespace {

inline bool disnan(double x) { return x != x; }

// LA_CONSTANTS (binary64): Blue's scaling constants.
constexpr double kTsml = 0x1p-511;
constexpr double kTbig = 0x1p+486;
constexpr double kSsml = 0x1p+537;
constexpr double kSbig = 0x1p-538;

void dlassq(blaslong n, const double* x, blaslong incx, double& scale, double& sumsq) {
    if (disnan(scale) || disnan(sumsq)) return;
    if (sumsq == 0.0) scale = 1.0;
    if (scale == 0.0) {
        scale = 1.0;
        sumsq = 0.0;
    }
    if (n <= 0) return;
    bool notbig = true;
    double asml = 0.0, amed = 0.0, abig = 0.0;
    blaslong ix = 0;
    if (incx < 0) ix = -(n - 1) * incx;
    for (blaslong i = 0; i < n; ++i) {
        double ax = std::fabs(x[ix]);
        if (ax > kTbig) {
            const double t = ax * kSbig;
            abig = abig + t * t;
            notbig = false;
        } else if (ax < kTsml) {
            if (notbig) {
                const double t = ax * kSsml;
                asml = asml + t * t;
            }
        } else {
            amed = amed + ax * ax;
        }
        ix += incx;
    }
    if (sumsq > 0.0) {
        double ax = scale * std::sqrt(sumsq);
        if (ax > kTbig) {
            if (scale > 1.0) {
                scale = scale * kSbig;
                abig = abig + scale * (scale * sumsq);
            } else {
                abig = abig + scale * (scale * (kSbig * (kSbig * sumsq)));
            }
        } else if (ax < kTsml) {
            if (notbig) {
                if (scale < 1.0) {
                    scale = scale * kSsml;
                    asml = asml + scale * (scale * sumsq);
                } else {
                    asml = asml + scale * (scale * (kSsml * (kSsml * sumsq)));
                }
            }
        } else {
            amed = amed + scale * (scale * sumsq);
        }
    }
    if (abig > 0.0) {
        if (amed > 0.0 || disnan(amed)) abig = abig + (amed * kSbig) * kSbig;
        scale = 1.0 / kSbig;
        sumsq = abig;
    } else if (asml > 0.0) {
        if (amed > 0.0 || disnan(amed)) {
            amed = std::sqrt(amed);
            asml = std::sqrt(asml) / kSsml;
            double ymin, ymax;
            if (asml > amed) {
                ymin = amed;
                ymax = asml;
            } else {
                ymin = asml;
                ymax = amed;
            }
            scale = 1.0;
            const double r = ymin / ymax;
            sumsq = (ymax * ymax) * (1.0 + r * r);
        } else {
            scale = 1.0 / kSsml;
            sumsq = asml;
        }
    } else {
        scale = 1.0;
        sumsq = amed;
    }
}

inline char upper(char c) { return (c >= 'a' && c <= 'z') ? static_cast<char>(c - 32) : c; }

}  // namespace

double dlange_native(char norm, blasint m, blasint n, const double* a, blasint lda, double* work) {
    double value = 0.0;
    const char nu = upper(norm);
    if (std::min(m, n) == 0) {
        value = 0.0;
    } else if (nu == 'M') {
        value = 0.0;
        for (blaslong j = 0; j < n; ++j)
            for (blaslong i = 0; i < m; ++i) {
                const double temp = std::fabs(a[i + j * lda]);
                if (value < temp || disnan(temp)) value = temp;
            }
    } else if (nu == 'O' || norm == '1') {
        value = 0.0;
        for (blaslong j = 0; j < n; ++j) {
            double sum = 0.0;
            for (blaslong i = 0; i < m; ++i) sum = sum + std::fabs(a[i + j * lda]);
            if (value < sum || disnan(sum)) value = sum;
        }
    } else if (nu == 'I') {
        for (blaslong i = 0; i < m; ++i) work[i] = 0.0;
        for (blaslong j = 0; j < n; ++j)
            for (blaslong i = 0; i < m; ++i) work[i] = work[i] + std::fabs(a[i + j * lda]);
        value = 0.0;
        for (blaslong i = 0; i < m; ++i) {
            const double temp = work[i];
            if (value < temp || disnan(temp)) value = temp;
        }
    } else if (nu == 'F' || nu == 'E') {
        double scale = 0.0, sum = 1.0;
        for (blaslong j = 0; j < n; ++j) dlassq(m, a + j * lda, 1, scale, sum);
        value = scale * std::sqrt(sum);
    }
    return value;
}

// ================================================================ DGECON
namespace {

constexpr double kSafeMin = 0x1p-1022;     // DLAMCH('S')
constexpr double kPrecision = 0x1p-52;     // DLAMCH('P')
constexpr double kOverflow = DBL_MAX;      // DLAMCH('O')

// gfortran MAX / MIN of two reals (no NaN in the paths reached here).
inline double max_of_two(double a, double b) { return (a >= b || b != b) ? a : b; }
inline double min_of_two(double a, double b) { return (a <= b || b != b) ? a : b; }

// DLACN2 (reverse communication), one-based ISAVE semantics.
void dlacn2(blasint n, double* v, double* x, blasint* isgn, double& est, blasint& kase,
            blasint* isave) {
    const blasint itmax = 5;
    if (kase == 0) {
        for (blasint i = 0; i < n; ++i) x[i] = 1.0 / static_cast<double>(n);
        kase = 1;
        isave[0] = 1;
        return;
    }
    auto label50 = [&]() {
        for (blasint i = 0; i < n; ++i) x[i] = 0.0;
        x[isave[1] - 1] = 1.0;
        kase = 1;
        isave[0] = 3;
    };
    auto label120 = [&]() {
        double altsgn = 1.0;
        for (blasint i = 1; i <= n; ++i) {
            x[i - 1] = altsgn * (1.0 + static_cast<double>(i - 1) / static_cast<double>(n - 1));
            altsgn = -altsgn;
        }
        kase = 1;
        isave[0] = 5;
    };
    switch (isave[0]) {
        case 1: {  // label 20
            if (n == 1) {
                v[0] = x[0];
                est = std::fabs(v[0]);
                kase = 0;
                return;
            }
            est = dasum_f(n, x, 1);
            for (blasint i = 0; i < n; ++i) {
                x[i] = (x[i] >= 0.0) ? 1.0 : -1.0;
                isgn[i] = static_cast<blasint>(std::lround(x[i]));
            }
            kase = 2;
            isave[0] = 2;
            return;
        }
        case 2: {  // label 40
            isave[1] = idamax_f(n, x, 1);
            isave[2] = 2;
            label50();
            return;
        }
        case 3: {  // label 70
            dcopy_f(n, x, 1, v, 1);
            const double estold = est;
            est = dasum_f(n, v, 1);
            bool changed = false;
            for (blasint i = 0; i < n; ++i) {
                const double xs = (x[i] >= 0.0) ? 1.0 : -1.0;
                if (static_cast<blasint>(std::lround(xs)) != isgn[i]) {
                    changed = true;
                    break;
                }
            }
            if (!changed || est <= estold) {
                label120();
                return;
            }
            for (blasint i = 0; i < n; ++i) {
                x[i] = (x[i] >= 0.0) ? 1.0 : -1.0;
                isgn[i] = static_cast<blasint>(std::lround(x[i]));
            }
            kase = 2;
            isave[0] = 4;
            return;
        }
        case 4: {  // label 110
            const blasint jlast = isave[1];
            isave[1] = idamax_f(n, x, 1);
            if ((x[jlast - 1] != std::fabs(x[isave[1] - 1])) && (isave[2] < itmax)) {
                isave[2] = isave[2] + 1;
                label50();
                return;
            }
            label120();
            return;
        }
        case 5: {  // label 140
            const double temp = 2.0 * (dasum_f(n, x, 1) / static_cast<double>(3 * n));
            if (temp > est) {
                dcopy_f(n, x, 1, v, 1);
                est = temp;
            }
            kase = 0;
            return;
        }
        default: kase = 0; return;
    }
}

// DLATRS for the four (uplo, trans, diag) combinations of DGECON.
void dlatrs(char uplo, char trans, char diag, char normin, blasint n, const double* a,
            blasint lda, double* x, double& scale, double* cnorm, blasint& info) {
    info = 0;
    const bool upper = (uplo == 'U');
    const bool notran = (trans == 'N');
    const bool nounit = (diag == 'N');
    scale = 1.0;
    if (n == 0) return;
    auto A = [&](blasint i, blasint j) -> double { return a[(i - 1) + static_cast<blaslong>(j - 1) * lda]; };
    auto X = [&](blasint i) -> double& { return x[i - 1]; };
    auto CN = [&](blasint i) -> double& { return cnorm[i - 1]; };
    const double smlnum = kSafeMin / kPrecision;
    const double bignum = 1.0 / smlnum;
    if (normin == 'N') {
        if (upper) {
            for (blasint j = 1; j <= n; ++j) CN(j) = dasum_f(j - 1, &a[static_cast<blaslong>(j - 1) * lda], 1);
        } else {
            for (blasint j = 1; j <= n - 1; ++j)
                CN(j) = dasum_f(n - j, &a[j + static_cast<blaslong>(j - 1) * lda], 1);
            CN(n) = 0.0;
        }
    }
    const blasint imax = idamax_f(n, cnorm, 1);
    double tmax = CN(imax);
    double tscal;
    if (tmax <= bignum) {
        tscal = 1.0;
    } else {
        if (tmax <= kOverflow) {
            tscal = 1.0 / (smlnum * tmax);
            dscal_f(n, tscal, cnorm, 1);
        } else {
            tmax = 0.0;
            double work[1];
            if (upper) {
                for (blasint j = 2; j <= n; ++j)
                    tmax = max_of_two(dlange_native('M', j - 1, 1, &a[static_cast<blaslong>(j - 1) * lda], 1, work), tmax);
            } else {
                for (blasint j = 1; j <= n - 1; ++j)
                    tmax = max_of_two(dlange_native('M', n - j, 1, &a[j + static_cast<blaslong>(j - 1) * lda], 1, work),
                                      tmax);
            }
            if (tmax <= kOverflow) {
                tscal = 1.0 / (smlnum * tmax);
                for (blasint j = 1; j <= n; ++j) {
                    if (CN(j) <= kOverflow) {
                        CN(j) = CN(j) * tscal;
                    } else {
                        CN(j) = 0.0;
                        if (upper) {
                            for (blasint i = 1; i <= j - 1; ++i) CN(j) = CN(j) + tscal * std::fabs(A(i, j));
                        } else {
                            for (blasint i = j + 1; i <= n; ++i) CN(j) = CN(j) + tscal * std::fabs(A(i, j));
                        }
                    }
                }
            } else {
                dtrsv_f(uplo, trans, diag, n, a, lda, x, 1);
                return;
            }
        }
    }
    blasint j = idamax_f(n, x, 1);
    double xmax = std::fabs(X(j));
    double xbnd = xmax;
    double grow = 0.0;
    blasint jfirst, jlast, jinc;
    if (notran) {
        if (upper) {
            jfirst = n;
            jlast = 1;
            jinc = -1;
        } else {
            jfirst = 1;
            jlast = n;
            jinc = 1;
        }
        if (tscal != 1.0) {
            grow = 0.0;
        } else if (nounit) {
            grow = 1.0 / max_of_two(xbnd, smlnum);
            xbnd = grow;
            bool jumped = false;
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) {
                    jumped = true;
                    break;
                }
                const double tjj = std::fabs(A(j, j));
                xbnd = min_of_two(xbnd, min_of_two(1.0, tjj) * grow);
                if (tjj + CN(j) >= smlnum) {
                    grow = grow * (tjj / (tjj + CN(j)));
                } else {
                    grow = 0.0;
                }
            }
            if (!jumped) grow = xbnd;
        } else {
            grow = min_of_two(1.0, 1.0 / max_of_two(xbnd, smlnum));
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) break;
                grow = grow * (1.0 / (1.0 + CN(j)));
            }
        }
    } else {
        if (upper) {
            jfirst = 1;
            jlast = n;
            jinc = 1;
        } else {
            jfirst = n;
            jlast = 1;
            jinc = -1;
        }
        if (tscal != 1.0) {
            grow = 0.0;
        } else if (nounit) {
            grow = 1.0 / max_of_two(xbnd, smlnum);
            xbnd = grow;
            bool jumped = false;
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) {
                    jumped = true;
                    break;
                }
                const double xj = 1.0 + CN(j);
                grow = min_of_two(grow, xbnd / xj);
                const double tjj = std::fabs(A(j, j));
                if (xj > tjj) xbnd = xbnd * (tjj / xj);
            }
            if (!jumped) grow = min_of_two(grow, xbnd);
        } else {
            grow = min_of_two(1.0, 1.0 / max_of_two(xbnd, smlnum));
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) break;
                const double xj = 1.0 + CN(j);
                grow = grow / xj;
            }
        }
    }
    if ((grow * tscal) > smlnum) {
        dtrsv_f(uplo, trans, diag, n, a, lda, x, 1);
    } else {
        if (xmax > bignum) {
            scale = bignum / xmax;
            dscal_f(n, scale, x, 1);
            xmax = bignum;
        }
        if (notran) {
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                double xj = std::fabs(X(j));
                double tjjs;
                bool skip = false;
                if (nounit) {
                    tjjs = A(j, j) * tscal;
                } else {
                    tjjs = tscal;
                    if (tscal == 1.0) skip = true;
                }
                if (!skip) {
                    const double tjj = std::fabs(tjjs);
                    if (tjj > smlnum) {
                        if (tjj < 1.0) {
                            if (xj > tjj * bignum) {
                                const double rec = 1.0 / xj;
                                dscal_f(n, rec, x, 1);
                                scale = scale * rec;
                                xmax = xmax * rec;
                            }
                        }
                        X(j) = X(j) / tjjs;
                        xj = std::fabs(X(j));
                    } else if (tjj > 0.0) {
                        if (xj > tjj * bignum) {
                            double rec = (tjj * bignum) / xj;
                            if (CN(j) > 1.0) rec = rec / CN(j);
                            dscal_f(n, rec, x, 1);
                            scale = scale * rec;
                            xmax = xmax * rec;
                        }
                        X(j) = X(j) / tjjs;
                        xj = std::fabs(X(j));
                    } else {
                        for (blasint i = 1; i <= n; ++i) X(i) = 0.0;
                        X(j) = 1.0;
                        xj = 1.0;
                        scale = 0.0;
                        xmax = 0.0;
                    }
                }
                // label 100
                if (xj > 1.0) {
                    double rec = 1.0 / xj;
                    if (CN(j) > (bignum - xmax) * rec) {
                        rec = rec * 0.5;
                        dscal_f(n, rec, x, 1);
                        scale = scale * rec;
                    }
                } else if (xj * CN(j) > (bignum - xmax)) {
                    dscal_f(n, 0.5, x, 1);
                    scale = scale * 0.5;
                }
                if (upper) {
                    if (j > 1) {
                        daxpy_f(j - 1, -X(j) * tscal, &a[static_cast<blaslong>(j - 1) * lda], 1, x, 1);
                        const blasint i = idamax_f(j - 1, x, 1);
                        xmax = std::fabs(X(i));
                    }
                } else {
                    if (j < n) {
                        daxpy_f(n - j, -X(j) * tscal, &a[j + static_cast<blaslong>(j - 1) * lda], 1, &X(j + 1), 1);
                        const blasint i = j + idamax_f(n - j, &X(j + 1), 1);
                        xmax = std::fabs(X(i));
                    }
                }
            }
        } else {
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                double xj = std::fabs(X(j));
                double uscal = tscal;
                double rec = 1.0 / max_of_two(xmax, 1.0);
                double tjjs = 0.0;
                if (CN(j) > (bignum - xj) * rec) {
                    rec = rec * 0.5;
                    if (nounit) {
                        tjjs = A(j, j) * tscal;
                    } else {
                        tjjs = tscal;
                    }
                    const double tjj = std::fabs(tjjs);
                    if (tjj > 1.0) {
                        rec = min_of_two(1.0, rec * tjj);
                        uscal = uscal / tjjs;
                    }
                    if (rec < 1.0) {
                        dscal_f(n, rec, x, 1);
                        scale = scale * rec;
                        xmax = xmax * rec;
                    }
                }
                double sumj = 0.0;
                if (uscal == 1.0) {
                    if (upper) {
                        sumj = ddot_f(j - 1, &a[static_cast<blaslong>(j - 1) * lda], 1, x, 1);
                    } else if (j < n) {
                        sumj = ddot_f(n - j, &a[j + static_cast<blaslong>(j - 1) * lda], 1, &X(j + 1), 1);
                    }
                } else {
                    if (upper) {
                        for (blasint i = 1; i <= j - 1; ++i) sumj = sumj + (A(i, j) * uscal) * X(i);
                    } else if (j < n) {
                        for (blasint i = j + 1; i <= n; ++i) sumj = sumj + (A(i, j) * uscal) * X(i);
                    }
                }
                if (uscal == tscal) {
                    X(j) = X(j) - sumj;
                    xj = std::fabs(X(j));
                    bool skip = false;
                    if (nounit) {
                        tjjs = A(j, j) * tscal;
                    } else {
                        tjjs = tscal;
                        if (tscal == 1.0) skip = true;
                    }
                    if (!skip) {
                        const double tjj = std::fabs(tjjs);
                        if (tjj > smlnum) {
                            if (tjj < 1.0) {
                                if (xj > tjj * bignum) {
                                    const double rr = 1.0 / xj;
                                    dscal_f(n, rr, x, 1);
                                    scale = scale * rr;
                                    xmax = xmax * rr;
                                }
                            }
                            X(j) = X(j) / tjjs;
                        } else if (tjj > 0.0) {
                            if (xj > tjj * bignum) {
                                const double rr = (tjj * bignum) / xj;
                                dscal_f(n, rr, x, 1);
                                scale = scale * rr;
                                xmax = xmax * rr;
                            }
                            X(j) = X(j) / tjjs;
                        } else {
                            for (blasint i = 1; i <= n; ++i) X(i) = 0.0;
                            X(j) = 1.0;
                            scale = 0.0;
                            xmax = 0.0;
                        }
                    }
                } else {
                    X(j) = X(j) / tjjs - sumj;
                }
                xmax = max_of_two(xmax, std::fabs(X(j)));
            }
        }
        scale = scale / tscal;
    }
    if (tscal != 1.0) dscal_f(n, 1.0 / tscal, cnorm, 1);
}

// DRSCL (OpenBLAS copy: DLABAD is a no-op for IEEE binary64).
void drscl(blasint n, double sa, double* sx, blasint incx) {
    if (n <= 0) return;
    const double smlnum = kSafeMin;
    const double bignum = 1.0 / smlnum;
    double cden = sa;
    double cnum = 1.0;
    for (;;) {
        const double cden1 = cden * smlnum;
        const double cnum1 = cnum / bignum;
        double mul;
        bool done;
        if (std::fabs(cden1) > std::fabs(cnum) && cnum != 0.0) {
            mul = smlnum;
            done = false;
            cden = cden1;
        } else if (std::fabs(cnum1) > std::fabs(cden)) {
            mul = bignum;
            done = false;
            cnum = cnum1;
        } else {
            mul = cnum / cden;
            done = true;
        }
        dscal_f(n, mul, sx, incx);
        if (done) break;
    }
}

}  // namespace

void dgecon_native(char norm, blasint n, const double* a, blasint lda, double anorm,
                   double* rcond, double* work, blasint* iwork, blasint* info) {
    const double hugeval = kOverflow;
    *info = 0;
    const bool onenrm = (norm == '1' || upper(norm) == 'O');
    if (!onenrm && upper(norm) != 'I') {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (lda < std::max(1, n)) {
        *info = -4;
    } else if (anorm < 0.0) {
        *info = -5;
    }
    if (*info != 0) {
        xerbla("DGECON", -*info);
        return;
    }
    *rcond = 0.0;
    if (n == 0) {
        *rcond = 1.0;
        return;
    } else if (anorm == 0.0) {
        return;
    } else if (disnan(anorm)) {
        *rcond = anorm;
        *info = -5;
        return;
    } else if (anorm > hugeval) {
        *info = -5;
        return;
    }
    const double smlnum = kSafeMin;
    double ainvnm = 0.0;
    char normin = 'N';
    const blasint kase1 = onenrm ? 1 : 2;
    blasint kase = 0;
    blasint isave[3] = {0, 0, 0};
    double sl = 1.0, su = 1.0;
    for (;;) {
        dlacn2(n, work + n, work, iwork, ainvnm, kase, isave);
        if (kase == 0) break;
        if (kase == kase1) {
            dlatrs('L', 'N', 'U', normin, n, a, lda, work, sl, work + 2 * static_cast<blaslong>(n), *info);
            dlatrs('U', 'N', 'N', normin, n, a, lda, work, su, work + 3 * static_cast<blaslong>(n), *info);
        } else {
            dlatrs('U', 'T', 'N', normin, n, a, lda, work, su, work + 3 * static_cast<blaslong>(n), *info);
            dlatrs('L', 'T', 'U', normin, n, a, lda, work, sl, work + 2 * static_cast<blaslong>(n), *info);
        }
        const double scale = sl * su;
        normin = 'Y';
        if (scale != 1.0) {
            const blasint ix = idamax_f(n, work, 1);
            if (scale < std::fabs(work[ix - 1]) * smlnum || scale == 0.0) return;  // GO TO 20
            drscl(n, scale, work, 1);
        }
    }
    if (ainvnm != 0.0) {
        *rcond = (1.0 / ainvnm) / anorm;
    } else {
        *info = 1;
        return;
    }
    if (disnan(*rcond) || *rcond > hugeval) *info = 1;
}

}  // namespace detail
}  // namespace tnx_ob033
