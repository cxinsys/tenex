// estimate_size_factors() and preprocess_cds(method = "PCA" or "LSI") of the Monocle 3 pathway on the host
// (preprocess.h).
// Build with -ffp-contract=off: every product and sum is rounded on its own unless written as std::fma.
//
// The norm of the dense path (self_product) follows the order of DSYRK of OpenBLAS 0.3.33 (BSD-3-Clause;
// THIRD_PARTY_NOTICES, item 4, OpenBLAS), and the truncated SVD calls the 0.3.33 routines of
// tenex/csrc/openblas_native (DNRM2, DDOT, DAXPY, DSCAL, DGEMV, DGEMM and DGESDD).
//
// Follows Monocle 3 1.4.27 (R/utils.R: estimate_size_factors, estimate_sf_sparse; R/preprocess_cds.R:
// preprocess_cds, normalize_expr_data, tfidf) (MIT license); notice below.
//
//   MIT License. YEAR: 2019. COPYRIGHT HOLDER: Cole Trapnell (monocle3 DESCRIPTION:
//   "License: MIT + file LICENSE").
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this
//   software and associated documentation files (the "Software"), to deal in the Software
//   without restriction, including without limitation the rights to use, copy, modify,
//   merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
//   permit persons to whom the Software is furnished to do so, subject to the following
//   conditions:
//   The above copyright notice and this permission notice shall be included in all copies
//   or substantial portions of the Software.
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
//   INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
//   PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
//   HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
//   CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE
//   OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#include "preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <string>

#include "../../openblas_native/include/openblas033_native.h"
#include "../../reference_float80.h"
#include "../common/host_memory.h"
#include "../common/parallel_ranges.h"
#include "../elementary/elementary.h"
#include "../elementary/log1p.h"
#include "../elementary/log2.h"
#include "../reference_rng/reference_rng.h"
#include "partial_svd.h"

namespace tnx_traj::mprep {
namespace {

using Wide = tnx_cpu::ReferenceFloat;   // x87 extended precision (or its exact software form)

constexpr int64_t kRowsPerThread = 256;
constexpr bool kFused = true;           // the libm results of the reference CPU (fused multiply-add)

int as_int(int64_t v) { return static_cast<int>(v); }

// The mean of R: an x87 sum divided by the count, then one correction pass (the x87 sum of the differences from the
// first mean, divided by the count) when the first mean is finite; rounded to binary64.
double reference_mean(const double* x, int64_t n) {
    const Wide count(static_cast<double>(n));
    Wide total(0.0);
    for (int64_t i = 0; i < n; ++i) total = total + Wide(x[i]);
    Wide mean = total / count;
    if (std::isfinite(static_cast<double>(mean))) {
        Wide drift(0.0);
        for (int64_t i = 0; i < n; ++i) drift = drift + (Wide(x[i]) - mean);
        mean = mean + drift / count;
    }
    return static_cast<double>(mean);
}

// y <- y - Y (Y^T y) for the first `cols` columns of the rows x w block Y (one classical Gram-Schmidt pass, the two
// products of OpenBLAS DGEMV with h = +0 first). The DGEMV kernels give every element of the result the same
// operations whatever the other elements: h_j those of its group of 4 columns (the columns after the last full group
// in the last group), y_i those of its row (the rows after the last multiple of 4 in the scalar tail). So the products
// split over threads by groups of 4 columns and by ranges of a multiple of 4 rows (the tail in the last range) give
// the bits of the one-thread call.
void gram_schmidt(const double* block, int64_t rows, int64_t cols, double* y, std::vector<double>* h,
                  int64_t threads) {
    if (cols < 1) return;
    h->assign(static_cast<size_t>(cols), 0.0);
    const char t = 'T', no = 'N';
    const int unit = 1, lda = as_int(rows);
    const double one = 1.0, minus_one = -1.0;
    const bool split = threads > 1 && rows * cols >= (int64_t{1} << 17);
    const int64_t column_units = split ? std::max<int64_t>(1, cols / 4) : 1;
    parallel_ranges(column_units, threads, 1, [&](int64_t u0, int64_t u1) {
        for (int64_t u = u0; u < u1; ++u) {
            const int64_t c0 = 4 * u, c1 = u + 1 == column_units ? cols : 4 * (u + 1);
            const int r = lda, c = as_int(c1 - c0);
            tnx_ob033::dgemv(&t, &r, &c, &one, block + c0 * rows, &lda, y, &unit, &one, h->data() + c0, &unit, 1);
        }
    });
    const int64_t row_units = split ? std::max<int64_t>(1, rows / 4096) : 1;
    parallel_ranges(row_units, threads, 1, [&](int64_t u0, int64_t u1) {
        for (int64_t u = u0; u < u1; ++u) {
            const int64_t r0 = 4 * ((rows / 4) * u / row_units);
            const int64_t r1 = u + 1 == row_units ? rows : 4 * ((rows / 4) * (u + 1) / row_units);
            const int r = as_int(r1 - r0), c = as_int(cols);
            tnx_ob033::dgemv(&no, &r, &c, &minus_one, block + r0, &lda, h->data(), &unit, &one, y + r0, &unit, 1);
        }
    });
}

double euclidean_length(const double* x, int64_t n) {
    const int len = as_int(n), unit = 1;
    return tnx_ob033::dnrm2(&len, x, &unit);
}

void scale(double* x, int64_t n, double s) {
    const int len = as_int(n), unit = 1;
    tnx_ob033::dscal(&len, &s, x, &unit);
}

void axpy(double a, const double* x, double* y, int64_t n) {
    const int len = as_int(n), unit = 1;
    tnx_ob033::daxpy(&len, &a, x, &unit, y, &unit);
}

// C (rows x cols, column-major, ld rows) <- M (rows x depth, ld rows) times the depth x cols matrix R (column-major,
// ld depth; with `transposed` the matrix R^T of a cols x depth matrix stored with ld depth, i.e. its first cols rows),
// as OpenBLAS 0.3.33 DGEMM ("N", "N" or "T") at one thread computes it. Above the size of its small-matrix kernels the
// rows run on up to `threads` threads (the pieces of its level-3 driver, the same bits).
void times_small(int64_t rows, int64_t cols, int64_t depth, const double* m, const double* r, bool transposed,
                 double* c, int64_t threads) {
    if (rows < 1 || cols < 1) return;
    if (threads > 1 && tnx_ob033::dgemm_nn_takes_driver(rows, cols, depth)) {
        // the driver packs op(R) alike for "N" and "T": the explicit transpose gives the same products
        std::vector<double> rhs(static_cast<size_t>(depth * cols));
        for (int64_t j = 0; j < cols; ++j)
            for (int64_t l = 0; l < depth; ++l)
                rhs[static_cast<size_t>(l + j * depth)] = transposed ? r[j + l * depth] : r[l + j * depth];
        parallel_ranges(rows, threads, 1024, [&](int64_t r0, int64_t r1) {
            tnx_ob033::dgemm_nn_part(rows, cols, depth, 1.0, m + r0, rows, rhs.data(), depth, c + r0, rows, r0, r1, 0,
                                     cols, 0, depth);
        });
        return;
    }
    const char no = 'N', tb = transposed ? 'T' : 'N';
    const int mr = as_int(rows), nc = as_int(cols), kd = as_int(depth);
    const double one = 1.0, zero = 0.0;
    tnx_ob033::dgemm(&no, &tb, &mr, &nc, &kd, &one, m, &mr, r, &kd, &zero, c, &mr, 1, 1);
}

// body(s0, s1) over ranges of the segments [0, segments) of a compressed matrix (ptr: segments + 1 offsets) that hold
// about the same number of stored entries, on up to `threads` threads. A segment's result must not depend on the
// others (then the results do not depend on the ranges).
template <class Body>
void entry_balanced(const int64_t* ptr, int64_t segments, int64_t threads, const Body& body) {
    if (segments <= 0) return;
    const int64_t total = ptr[segments] - ptr[0];
    const int64_t units = std::min<int64_t>(segments, std::max<int64_t>(1, std::min<int64_t>(4 * threads,
                                                                                               total / 4096 + 1)));
    if (units <= 1 || threads <= 1) {
        body(0, segments);
        return;
    }
    std::vector<int64_t> bounds(static_cast<size_t>(units + 1), segments);
    bounds[0] = 0;
    for (int64_t u = 1; u < units; ++u) {
        const int64_t target = ptr[0] + total * u / units;
        bounds[static_cast<size_t>(u)] = std::upper_bound(ptr, ptr + segments + 1, target) - ptr - 1;
    }
    // (the bounds do not decrease: the targets increase)
    run_units(units, threads, [&](int64_t u) {
        const int64_t s0 = bounds[static_cast<size_t>(u)], s1 = bounds[static_cast<size_t>(u + 1)];
        if (s0 < s1) body(s0, s1);
    });
}

// ---------------------------------------------------------------- the sparse cells x kept genes matrix

// A (m cells x n kept genes) in both compressed forms: by kept gene (the entries of a gene in increasing cell order)
// for the products with A^T, by cell (the entries of a cell in increasing kept-gene position) for the products with A.
struct SparseCellsByGenes {
    int64_t m = 0, n = 0;
    std::vector<int64_t> col_ptr;    // n + 1
    std::vector<int32_t> col_cell;
    std::vector<double> col_value;
    std::vector<int64_t> row_ptr;    // m + 1
    std::vector<int32_t> row_gene;   // kept-gene position
    std::vector<double> row_value;
};

// The positions [first, last) of the stored entries of cell c whose genes lie in [g0, g1) (the genes of a cell are
// increasing).
inline void gene_range_of_cell(const Counts& counts, int64_t c, int64_t g0, int64_t g1, int64_t* first, int64_t* last) {
    const int32_t* begin = counts.col + counts.row_ptr[c];
    const int32_t* end = counts.col + counts.row_ptr[c + 1];
    *first = std::lower_bound(begin, end, static_cast<int32_t>(g0)) - counts.col;
    *last = g1 >= counts.n_genes ? end - counts.col : std::lower_bound(begin, end, static_cast<int32_t>(g1)) - counts.col;
}

// The cells x kept genes matrix in both compressed forms, directly from the counts and the normalized value of each
// stored entry of a kept gene (value_of(e, c): entry e of cell c): the column form by a counting sort that threads run over ranges of genes (each takes the cells in
// increasing order, so a column holds its cells in increasing order), the row form from the column form.
template <class ValueOf>
SparseCellsByGenes cells_by_kept_genes(const Counts& counts, const ValueOf& value_of,
                                       const std::vector<int64_t>& kept, int64_t threads) {
    SparseCellsByGenes a;
    const int64_t n_cells = counts.n_cells, n_genes = counts.n_genes, nnz = counts.row_ptr[n_cells];
    a.m = n_cells;
    a.n = static_cast<int64_t>(kept.size());
    // the kept positions of every gene, in increasing position (use_genes may repeat a gene)
    std::vector<int64_t> position_ptr(static_cast<size_t>(n_genes + 1), 0);
    for (const int64_t g : kept) ++position_ptr[static_cast<size_t>(g) + 1];
    for (int64_t g = 0; g < n_genes; ++g) position_ptr[static_cast<size_t>(g + 1)] += position_ptr[static_cast<size_t>(g)];
    std::vector<int64_t> positions(kept.size());
    {
        std::vector<int64_t> next(position_ptr.begin(), position_ptr.end() - 1);
        for (int64_t j = 0; j < a.n; ++j)
            positions[static_cast<size_t>(next[static_cast<size_t>(kept[static_cast<size_t>(j)])]++)] = j;
    }
    std::vector<int64_t> per_gene(static_cast<size_t>(n_genes), 0);
    for (int64_t e = 0; e < nnz; ++e) ++per_gene[static_cast<size_t>(counts.col[e])];
    a.col_ptr.assign(static_cast<size_t>(a.n + 1), 0);
    for (int64_t j = 0; j < a.n; ++j)
        a.col_ptr[static_cast<size_t>(j + 1)] =
            a.col_ptr[static_cast<size_t>(j)] + per_gene[static_cast<size_t>(kept[static_cast<size_t>(j)])];
    const int64_t entries = a.col_ptr[static_cast<size_t>(a.n)];
    a.col_cell.resize(static_cast<size_t>(entries));
    a.col_value.resize(static_cast<size_t>(entries));
    parallel_ranges(n_genes, threads, 1, [&](int64_t g0, int64_t g1) {
        if (position_ptr[static_cast<size_t>(g0)] == position_ptr[static_cast<size_t>(g1)]) return;
        std::vector<int64_t> fill(static_cast<size_t>(g1 - g0), 0);
        for (int64_t c = 0; c < n_cells; ++c) {
            int64_t first = 0, last = 0;
            gene_range_of_cell(counts, c, g0, g1, &first, &last);
            for (int64_t e = first; e < last; ++e) {
                const int64_t g = counts.col[e];
                const int64_t p0 = position_ptr[static_cast<size_t>(g)], p1 = position_ptr[static_cast<size_t>(g + 1)];
                if (p0 == p1) continue;
                const int64_t rank = fill[static_cast<size_t>(g - g0)]++;
                const double value = value_of(e, c);
                for (int64_t p = p0; p < p1; ++p) {
                    const int64_t at = a.col_ptr[static_cast<size_t>(positions[static_cast<size_t>(p)])] + rank;
                    a.col_cell[static_cast<size_t>(at)] = static_cast<int32_t>(c);
                    a.col_value[static_cast<size_t>(at)] = value;
                }
            }
        }
    });
    a.row_ptr.assign(static_cast<size_t>(n_cells + 1), 0);
    for (int64_t e = 0; e < entries; ++e) ++a.row_ptr[static_cast<size_t>(a.col_cell[static_cast<size_t>(e)]) + 1];
    for (int64_t c = 0; c < n_cells; ++c) a.row_ptr[static_cast<size_t>(c + 1)] += a.row_ptr[static_cast<size_t>(c)];
    a.row_gene.resize(static_cast<size_t>(entries));
    a.row_value.resize(static_cast<size_t>(entries));
    std::vector<int64_t> fill(a.row_ptr.begin(), a.row_ptr.end() - 1);
    for (int64_t j = 0; j < a.n; ++j)
        for (int64_t e = a.col_ptr[static_cast<size_t>(j)]; e < a.col_ptr[static_cast<size_t>(j + 1)]; ++e) {
            const int64_t at = fill[static_cast<size_t>(a.col_cell[static_cast<size_t>(e)])]++;
            a.row_gene[static_cast<size_t>(at)] = static_cast<int32_t>(j);
            a.row_value[static_cast<size_t>(at)] = a.col_value[static_cast<size_t>(e)];
        }
    return a;
}

// The mean and standard deviation of every column of A (binary64: the sum of the stored entries in increasing cell
// order divided by m; the z implicit zeros as one term z mean^2, formed as (z mean) mean, then (x - mean)^2 of every
// stored entry in order, divided by m - 1).
void column_statistics(const SparseCellsByGenes& a, int64_t threads, std::vector<double>* center,
                       std::vector<double>* spread) {
    center->assign(static_cast<size_t>(a.n), 0.0);
    spread->assign(static_cast<size_t>(a.n), 0.0);
    const double cells = static_cast<double>(a.m);
    const double dof = static_cast<double>(a.m - 1);
    parallel_ranges(a.n, threads, kRowsPerThread, [&](int64_t j0, int64_t j1) {
        for (int64_t j = j0; j < j1; ++j) {
            const int64_t e0 = a.col_ptr[static_cast<size_t>(j)], e1 = a.col_ptr[static_cast<size_t>(j + 1)];
            double total = 0.0;
            for (int64_t e = e0; e < e1; ++e) total = total + a.col_value[static_cast<size_t>(e)];
            const double mean = total / cells;
            const double zeros = static_cast<double>(a.m - (e1 - e0));
            double squares = (zeros * mean) * mean;
            for (int64_t e = e0; e < e1; ++e) {
                const double d = a.col_value[static_cast<size_t>(e)] - mean;
                squares = squares + d * d;
            }
            (*center)[static_cast<size_t>(j)] = mean;
            (*spread)[static_cast<size_t>(j)] = std::sqrt(squares / dof);
        }
    });
}

// ---------------------------------------------------------------- the operations of the truncated SVD on the host

class HostSparseOps {
public:
    HostSparseOps(const SparseCellsByGenes& a, const double* center, const double* spread, int64_t w, int64_t threads)
        : a_(a), center_(center), spread_(spread), m_(a.m), n_(a.n), w_(w), threads_(threads),
          p_(static_cast<size_t>(a.n * w), 0.0), q_(static_cast<size_t>(a.m * w), 0.0), r_(static_cast<size_t>(a.n), 0.0),
          xs_(static_cast<size_t>(a.n), 0.0) {}

    void load_p(int64_t j, const double* v) { std::memcpy(p(j), v, sizeof(double) * n_); }
    void load_q(int64_t j, const double* v) { std::memcpy(q(j), v, sizeof(double) * m_); }
    void load_r(const double* v) { std::memcpy(r_.data(), v, sizeof(double) * n_); }
    double norm_p(int64_t j) { return length(p(j), n_); }
    double norm_q(int64_t j) { return length(q(j), m_); }
    double norm_r() { return length(r_.data(), n_); }
    void scale_p(int64_t j, double s) { scale(p(j), n_, s); }
    void scale_q(int64_t j, double s) { scale(q(j), m_, s); }
    void scale_r(double s) { scale(r_.data(), n_, s); }
    void axpy_r(double s, int64_t j) { axpy(s, p(j), r_.data(), n_); }
    void axpy_q(double s, int64_t from, int64_t to) { axpy(s, q(from), q(to), m_); }
    void orth_q(int64_t cols, int64_t j) { orthogonalize(q_.data(), m_, cols, q(j)); }
    void orth_r(int64_t cols) { orthogonalize(p_.data(), n_, cols, r_.data()); }
    void p_from_r(int64_t j, double s) {
        std::memcpy(p(j), r_.data(), sizeof(double) * n_);
        scale(p(j), n_, s);
    }

    // Q_jq <- Ac P_jp: (P_jp / s) through the cells' entries in kept-gene order, then minus c . (P_jp / s).
    void left(int64_t jp, int64_t jq) {
        sparse_left(a_.row_ptr.data(), a_.row_gene.data(), a_.row_value.data(), m_, n_, p(jp), spread_, center_,
                    threads_, xs_.data(), q(jq));
    }

    // r <- Ac^T Q_jq: the sum of every gene's entries times z in increasing cell order, divided by s, minus
    // ((sum z) c) / s.
    void right(int64_t jq) {
        sparse_right(a_.col_ptr.data(), a_.col_cell.data(), a_.col_value.data(), m_, n_, q(jq), spread_, center_,
                     threads_, r_.data());
    }

    // The new leading columns are formed in a second basis, which then holds the columns after them unchanged (they
    // are used again only by the results after the last allowed restart) and replaces the first.
    void restart(int64_t kept, const double* vt, const double* u) {
        p_next_.resize(p_.size());
        q_next_.resize(q_.size());
        product(n_, kept, p_.data(), vt, true, p_next_.data());
        std::memcpy(p_next_.data() + kept * n_, r_.data(), sizeof(double) * n_);
        std::memcpy(p_next_.data() + (kept + 1) * n_, p_.data() + (kept + 1) * n_, sizeof(double) * n_ * (w_ - kept - 1));
        product(m_, kept, q_.data(), u, false, q_next_.data());
        std::memcpy(q_next_.data() + kept * m_, q_.data() + kept * m_, sizeof(double) * m_ * (w_ - kept));
        p_.swap(p_next_);
        q_.swap(q_next_);
    }

    void finish(int64_t k, const double* vt, const double* u, double* left_out, double* right_out) {
        product(m_, k, q_.data(), u, false, left_out);
        product(n_, k, p_.data(), vt, true, right_out);
    }

private:
    double* p(int64_t j) { return p_.data() + j * n_; }
    double* q(int64_t j) { return q_.data() + j * m_; }

    double length(const double* x, int64_t len) const { return euclidean_length(x, len); }
    void orthogonalize(const double* block, int64_t rows, int64_t cols, double* y) {
        basis_orthogonalize(block, rows, cols, y, threads_);
    }
    // out (rows x cols) <- M (rows x w) times the first cols columns of R (or of R^T)
    void product(int64_t rows, int64_t cols, const double* m, const double* r, bool transposed, double* out) {
        times_small(rows, cols, w_, m, r, transposed, out, threads_);
    }

    const SparseCellsByGenes& a_;
    const double* center_;
    const double* spread_;
    int64_t m_, n_, w_, threads_;
    std::vector<double> p_, q_, r_, xs_, p_next_, q_next_;
};

// ---------------------------------------------------------------- the full SVD of a small matrix

// The full SVD of the dense m x n matrix (column-major) by DGESDD (JOBZ 'S', the workspace of its query) of OpenBLAS
// 0.3.33: the leading k singular values, left vectors (m x k) and right vectors (n x k), both column-major.
Status full_svd(std::vector<double> dense, int64_t m, int64_t n, int64_t k, std::vector<double>* d,
                std::vector<double>* left, std::vector<double>* right, Diagnostics* diagnostics) {
    const int64_t mn = std::min(m, n);
    std::vector<double> s(static_cast<size_t>(mn)), u(static_cast<size_t>(m * mn)), vt(static_cast<size_t>(mn * n));
    std::vector<int> pivots(static_cast<size_t>(8 * mn));
    const char job = 'S';
    const int mi = as_int(m), ni = as_int(n), mni = as_int(mn);
    int info = 0, query = -1;
    double proposed = 0.0;
    tnx_ob033::dgesdd(&job, &mi, &ni, dense.data(), &mi, s.data(), u.data(), &mi, vt.data(), &mni, &proposed, &query,
                      pivots.data(), &info, 1);
    int size = std::max(1, static_cast<int>(proposed));
    std::vector<double> work(static_cast<size_t>(size));
    tnx_ob033::dgesdd(&job, &mi, &ni, dense.data(), &mi, s.data(), u.data(), &mi, vt.data(), &mni, work.data(), &size,
                      pivots.data(), &info, 1);
    if (info != 0) {
        if (diagnostics) diagnostics->message = "the SVD of the centered and scaled matrix did not succeed (values "
                                                "that are not finite)";
        return Status::numerical_failure;
    }
    d->assign(s.begin(), s.begin() + k);
    left->assign(u.begin(), u.begin() + m * k);
    right->assign(static_cast<size_t>(n * k), 0.0);
    for (int64_t q = 0; q < k; ++q)
        for (int64_t g = 0; g < n; ++g) (*right)[static_cast<size_t>(g + q * n)] = vt[static_cast<size_t>(q + g * mn)];
    return Status::ok;
}

// ---------------------------------------------------------------- the dense normalization path

// x^T x as OpenBLAS 0.3.33 DSYRK ("U", "T", one column of `len` values, alpha 1, beta 0) forms it at one thread: K
// panels of 384 values (a remainder between 384 and 768 split in two, the first half rounded up), each one fused
// chain from +0, added in order.
double self_product(const double* x, int64_t len) {
    constexpr int64_t panel = 384;
    double total = 0.0;
    for (int64_t start = 0; start < len;) {
        int64_t count = len - start;
        if (count >= 2 * panel) count = panel;
        else if (count > panel) count = (count + 1) / 2;
        double acc = 0.0;
        for (int64_t i = start; i < start + count; ++i) acc = std::fma(x[i], x[i], acc);
        total = total + acc;
        start += count;
    }
    return total;
}

// The variant of the truncated SVD that Monocle reaches for a dense matrix (m x n, column-major), with the operations
// of the reference: vectors divided by their norm, a norm the square root of x^T x from DSYRK, the products with the
// matrix by DGEMM (A x with one column, z^T A with one row), the inner product of the centering by DGEMV "T" of one
// column, the Gram-Schmidt products by DGEMV "T" and "N" (beta 0) with the difference taken afterwards, the products
// of the restarts by DGEMM "N", "N" with the right vectors transposed beforehand (DGEMV for one column), the small SVD
// by DGESDD with the workspace of its query; Ritz values accepted among the first k only, the largest Ritz value kept
// over the sweeps (at least (2^-52)^(2/3)), at most three more vectors kept than k (at most w - 1), a vanished first
// vector of a later sweep replaced by a random direction, and the results formed from consistent bases when the
// restarts run out.
class DenseSvd {
public:
    DenseSvd(const std::vector<double>& a, int64_t m, int64_t n, const double* center, const double* spread,
             int64_t w)
        : a_(a), m_(m), n_(n), w_(w), center_(center), spread_(spread), p_(static_cast<size_t>(n * w), 0.0),
          q_(static_cast<size_t>(m * w), 0.0), r_(static_cast<size_t>(n), 0.0), xs_(static_cast<size_t>(n), 0.0),
          t_(static_cast<size_t>(std::max(m, n)), 0.0) {}

    Status run(const SvdControl& control, reference_rng::RngState* rng, SvdOutcome* out, Diagnostics* diagnostics) {
        const int64_t k = control.k, w = w_;
        auto fail = [&](Status status, const char* why) {
            if (diagnostics) diagnostics->message = why;
            return status;
        };
        out->start = normal_draws(rng, n_);
        std::memcpy(p(0), out->start.data(), sizeof(double) * n_);
        divide(p(0), n_, length(p(0), n_));
        std::vector<double> b(static_cast<size_t>(w * w), 0.0), previous(static_cast<size_t>(w), 0.0), sv, u, vt;
        std::vector<double> coupling(static_cast<size_t>(w), 0.0);
        auto at = [&](int64_t row, int64_t col) -> double& { return b[static_cast<size_t>(row + col * w)]; };
        int64_t kept = 0, sweeps = 0, products = 0;
        double largest = 0.0;
        bool converged = false;
        constexpr double floor = 0x1.428a2f98d7292p-35;   // (2^-52)^(2/3)
        for (;;) {
            throw_if_stopped();
            const int64_t first = sweeps == 0 ? 0 : kept;
            left(first, first);
            ++products;
            if (sweeps > 0) orthogonalize(q_.data(), m_, first, q(first));
            double alpha = length(q(first), m_);
            if (std::isnan(alpha) || (sweeps == 0 && alpha < kBreakdown))
                return fail(Status::reference_error, kZeroStartMessage);
            if (alpha < kBreakdown) {
                const std::vector<double> draw = normal_draws(rng, m_);
                std::memcpy(q(first), draw.data(), sizeof(double) * m_);
                orthogonalize(q_.data(), m_, first, q(first));
                divide(q(first), m_, length(q(first), m_));
                alpha = 0.0;
            } else {
                divide(q(first), m_, alpha);
            }
            for (int64_t j = first; j < w; ++j) {
                right(j);
                ++products;
                for (int64_t g = 0; g < n_; ++g) r_[static_cast<size_t>(g)] = r_[static_cast<size_t>(g)] - alpha * p(j)[g];
                orthogonalize(p_.data(), n_, j + 1, r_.data());
                if (j + 1 == w) {
                    at(w - 1, w - 1) = alpha;
                    break;
                }
                double beta = length(r_.data(), n_);
                if (beta < kBreakdown) {
                    const std::vector<double> draw = normal_draws(rng, n_);
                    std::memcpy(r_.data(), draw.data(), sizeof(double) * n_);
                    orthogonalize(p_.data(), n_, j + 1, r_.data());
                    std::memcpy(p(j + 1), r_.data(), sizeof(double) * n_);
                    divide(p(j + 1), n_, length(r_.data(), n_));
                    beta = 0.0;
                } else {
                    std::memcpy(p(j + 1), r_.data(), sizeof(double) * n_);
                    divide(p(j + 1), n_, beta);
                }
                at(j, j) = alpha;
                at(j, j + 1) = beta;
                left(j + 1, j + 1);
                ++products;
                for (int64_t i = 0; i < m_; ++i) q(j + 1)[i] = q(j + 1)[i] - beta * q(j)[i];
                orthogonalize(q_.data(), m_, j + 1, q(j + 1));
                alpha = length(q(j + 1), m_);
                if (alpha < kBreakdown) {
                    const std::vector<double> draw = normal_draws(rng, m_);
                    std::memcpy(q(j + 1), draw.data(), sizeof(double) * m_);
                    orthogonalize(q_.data(), m_, j + 1, q(j + 1));
                    divide(q(j + 1), m_, length(q(j + 1), m_));
                    alpha = 0.0;
                } else {
                    divide(q(j + 1), m_, alpha);
                }
            }
            const double closing = alpha;
            const double residual = length(r_.data(), n_);
            divide(r_.data(), n_, residual);
            if (small_svd(w, b, &sv, &u, &vt) != 0)
                return fail(Status::numerical_failure, "the projected matrix of the truncated SVD is not finite");
            largest = sweeps == 0 ? sv[0] : std::max(largest, sv[0]);
            largest = std::max(floor, largest);
            const double bound = control.tol * largest;
            int64_t accepted = 0, small_residuals = 0;
            for (int64_t q = 0; q < w; ++q)
                coupling[static_cast<size_t>(q)] = residual * u[static_cast<size_t>((w - 1) + q * w)];
            for (int64_t q = 0; q < k; ++q) {
                const double value = sv[static_cast<size_t>(q)];
                const bool small = std::fabs(coupling[static_cast<size_t>(q)]) < bound;
                if (small) ++small_residuals;
                if (small && std::fabs(value - previous[static_cast<size_t>(q)]) / value < control.movement_tolerance) ++accepted;
            }
            ++sweeps;
            if (accepted >= k || closing == 0.0) {
                converged = true;
                break;
            }
            if (sweeps >= control.max_restarts) break;
            kept = std::min(std::max(std::max(kept, k), k + std::min<int64_t>(small_residuals, 3)), w - 1);
            previous = sv;
            std::vector<double> rotated(static_cast<size_t>(n_ * kept)), turned(static_cast<size_t>(m_ * kept));
            product(n_, kept, p_.data(), vt.data(), true, rotated.data());
            std::copy(rotated.begin(), rotated.end(), p_.begin());
            std::memcpy(p(kept), r_.data(), sizeof(double) * n_);
            product(m_, kept, q_.data(), u.data(), false, turned.data());
            std::copy(turned.begin(), turned.end(), q_.begin());
            std::fill(b.begin(), b.end(), 0.0);
            for (int64_t q = 0; q < kept; ++q) {
                at(q, q) = sv[static_cast<size_t>(q)];
                at(q, kept) = coupling[static_cast<size_t>(q)];
            }
        }
        out->d.assign(sv.begin(), sv.begin() + k);
        out->U.assign(static_cast<size_t>(m_ * k), 0.0);
        out->V.assign(static_cast<size_t>(n_ * k), 0.0);
        product(m_, k, q_.data(), u.data(), false, out->U.data());
        product(n_, k, p_.data(), vt.data(), true, out->V.data());
        out->restarts = sweeps;
        out->products = products;
        out->converged = converged;
        if (diagnostics) {
            if (!converged) diagnostics->warnings.push_back(unmet_tolerance_warning(control.max_restarts));
            if (control.tol * out->d[0] < 0x1p-52) diagnostics->warnings.push_back(kTinyToleranceWarning);
        }
        return Status::ok;
    }

private:
    double* p(int64_t j) { return p_.data() + j * n_; }
    double* q(int64_t j) { return q_.data() + j * m_; }

    static double length(const double* x, int64_t n) { return std::sqrt(self_product(x, n)); }
    static void divide(double* x, int64_t n, double s) {
        for (int64_t i = 0; i < n; ++i) x[i] = x[i] / s;
    }
    // y <- y - Y (Y^T y): the two products by DGEMV with beta 0, the difference afterwards
    void orthogonalize(const double* block, int64_t rows, int64_t cols, double* y) {
        if (cols < 1) return;
        h_.assign(static_cast<size_t>(cols), 0.0);
        const char t = 'T', no = 'N';
        const int r = as_int(rows), c = as_int(cols), unit = 1;
        const double one = 1.0, zero = 0.0;
        tnx_ob033::dgemv(&t, &r, &c, &one, block, &r, y, &unit, &zero, h_.data(), &unit, 1);
        tnx_ob033::dgemv(&no, &r, &c, &one, block, &r, h_.data(), &unit, &zero, t_.data(), &unit, 1);
        for (int64_t i = 0; i < rows; ++i) y[i] = y[i] - t_[static_cast<size_t>(i)];
    }
    // Q_jq <- A (P_jp / s) by DGEMM with one column, minus the inner product of the centering (DGEMV "T", one column)
    void left(int64_t jp, int64_t jq) {
        const double* x = p(jp);
        if (spread_ != nullptr) {
            for (int64_t g = 0; g < n_; ++g) xs_[static_cast<size_t>(g)] = x[g] / spread_[g];
            x = xs_.data();
        }
        const char no = 'N', t = 'T';
        const int mr = as_int(m_), nc = as_int(n_), one_int = 1;
        const double one = 1.0, zero = 0.0;
        tnx_ob033::dgemm(&no, &no, &mr, &one_int, &nc, &one, a_.data(), &mr, x, &nc, &zero, q(jq), &mr, 1, 1);
        if (center_ != nullptr) {
            double offset = 0.0;
            tnx_ob033::dgemv(&t, &nc, &one_int, &one, center_, &nc, x, &one_int, &zero, &offset, &one_int, 1);
            for (int64_t i = 0; i < m_; ++i) q(jq)[i] = q(jq)[i] - offset;
        }
    }
    // r <- (Q_jq^T A by DGEMM with one row) / s - ((sum of Q_jq) c) / s
    void right(int64_t jq) {
        const char no = 'N';
        const int mr = as_int(m_), nc = as_int(n_), one_int = 1;
        const double one = 1.0, zero = 0.0;
        tnx_ob033::dgemm(&no, &no, &one_int, &nc, &mr, &one, q(jq), &one_int, a_.data(), &mr, &zero, r_.data(),
                         &one_int, 1, 1);
        if (spread_ != nullptr)
            for (int64_t g = 0; g < n_; ++g) r_[static_cast<size_t>(g)] = r_[static_cast<size_t>(g)] / spread_[g];
        if (center_ != nullptr) {
            const double weight = extended_sum(q(jq), m_);
            for (int64_t g = 0; g < n_; ++g) {
                double shift = weight * center_[g];
                if (spread_ != nullptr) shift = shift / spread_[g];
                r_[static_cast<size_t>(g)] = r_[static_cast<size_t>(g)] - shift;
            }
        }
    }
    // out (rows x cols) <- M (rows x w) times the first cols columns of R (or of R^T, transposed first) by DGEMM
    // "N", "N" (DGEMV "N" for one column)
    void product(int64_t rows, int64_t cols, const double* m, const double* r, bool transposed, double* out) {
        std::vector<double> rhs(static_cast<size_t>(w_ * cols));
        for (int64_t c = 0; c < cols; ++c)
            for (int64_t l = 0; l < w_; ++l)
                rhs[static_cast<size_t>(l + c * w_)] = transposed ? r[c + l * w_] : r[l + c * w_];
        const char no = 'N';
        const int mr = as_int(rows), nc = as_int(cols), kd = as_int(w_), unit = 1;
        const double one = 1.0, zero = 0.0;
        if (cols == 1)
            tnx_ob033::dgemv(&no, &mr, &kd, &one, m, &mr, rhs.data(), &unit, &zero, out, &unit, 1);
        else
            tnx_ob033::dgemm(&no, &no, &mr, &nc, &kd, &one, m, &mr, rhs.data(), &kd, &zero, out, &mr, 1, 1);
    }
    // the sum of R: an x87 sum in order, rounded to binary64
    static double extended_sum(const double* x, int64_t n) {
        Wide total(0.0);
        for (int64_t i = 0; i < n; ++i) total = total + Wide(x[i]);
        return static_cast<double>(total);
    }
    static int small_svd(int64_t w, const std::vector<double>& b, std::vector<double>* sv, std::vector<double>* u,
                         std::vector<double>* vt) {
        std::vector<double> input(b);
        sv->assign(static_cast<size_t>(w), 0.0);
        u->assign(static_cast<size_t>(w * w), 0.0);
        vt->assign(static_cast<size_t>(w * w), 0.0);
        std::vector<int> pivots(static_cast<size_t>(8 * w));
        const char job = 'S';
        const int wi = as_int(w);
        int info = 0, query = -1;
        double proposed = 0.0;
        tnx_ob033::dgesdd(&job, &wi, &wi, input.data(), &wi, sv->data(), u->data(), &wi, vt->data(), &wi, &proposed,
                          &query, pivots.data(), &info, 1);
        int size = std::max(1, static_cast<int>(proposed));
        std::vector<double> work(static_cast<size_t>(size));
        tnx_ob033::dgesdd(&job, &wi, &wi, input.data(), &wi, sv->data(), u->data(), &wi, vt->data(), &wi, work.data(),
                          &size, pivots.data(), &info, 1);
        return info;
    }

    const std::vector<double>& a_;
    int64_t m_, n_, w_;
    const double* center_;
    const double* spread_;
    std::vector<double> p_, q_, r_, xs_, t_, h_;
};

// The dense column statistics (binary64 sums over the cells in order): the mean as the sum divided by m; the standard
// deviation from the squared differences from the mean refined by one correction pass (the mean of the differences
// from the first mean added to it), divided by m - 1.
void dense_statistics(const std::vector<double>& a, int64_t m, int64_t n, int64_t threads, std::vector<double>* center,
                      std::vector<double>* spread) {
    center->assign(static_cast<size_t>(n), 0.0);
    spread->assign(static_cast<size_t>(n), 0.0);
    const double cells = static_cast<double>(m);
    parallel_ranges(n, threads, 16, [&](int64_t j0, int64_t j1) {
        for (int64_t j = j0; j < j1; ++j) {
            const double* x = a.data() + j * m;
            double total = 0.0;
            for (int64_t i = 0; i < m; ++i) total = total + x[i];
            const double mean = total / cells;
            double drift = 0.0;
            for (int64_t i = 0; i < m; ++i) drift = drift + (x[i] - mean);
            const double refined = mean + drift / cells;
            double squares = 0.0;
            for (int64_t i = 0; i < m; ++i) {
                const double d = x[i] - refined;
                squares = squares + d * d;
            }
            (*center)[static_cast<size_t>(j)] = mean;
            (*spread)[static_cast<size_t>(j)] = std::sqrt(squares / static_cast<double>(m - 1));
        }
    });
}


// ---------------------------------------------------------------- normalization and gene selection

// The normalized matrix of preprocess_cds and its kept genes.
struct NormalizedCounts {
    bool dense = false;
    std::vector<double> values;   // sparse: one value per stored entry of the counts
    std::vector<double> matrix;   // dense: n_genes x n_cells, the values of a gene contiguous
    std::vector<int64_t> kept;
};

void normalize_counts(const Counts& counts, const double* size_factors, const PreprocessSettings& settings,
                      const Normalization& norm, int64_t threads, NormalizedCounts* out) {
    const int64_t n_cells = counts.n_cells, n_genes = counts.n_genes;
    out->dense = norm.dense;
    if (settings.kept_given && !norm.dense) {
        // (the kept genes found already: the values of their entries are formed as the kept matrix is built)
        out->kept = settings.kept;
        return;
    }
    std::vector<double> row_sums(static_cast<size_t>(n_genes));
    if (!norm.dense) {
        const int64_t nnz = counts.row_ptr[n_cells];
        out->values.resize(static_cast<size_t>(nnz));
        parallel_ranges(n_cells, threads, kRowsPerThread, [&](int64_t c0, int64_t c1) {
            for (int64_t c = c0; c < c1; ++c)
                for (int64_t e = counts.row_ptr[c]; e < counts.row_ptr[c + 1]; ++e)
                    out->values[static_cast<size_t>(e)] = normalized_sparse(
                        counts.value[e], size_factors[c], norm.method,
                        [](double v) { return elem::log2_ref(v, kFused); });
        });
        // the sum of every gene over its entries in increasing cell order (threads over ranges of genes)
        parallel_ranges(n_genes, threads, 1, [&](int64_t g0, int64_t g1) {
            for (int64_t c = 0; c < n_cells; ++c) {
                int64_t first = 0, last = 0;
                gene_range_of_cell(counts, c, g0, g1, &first, &last);
                for (int64_t e = first; e < last; ++e) {
                    double& sum = row_sums[static_cast<size_t>(counts.col[e])];
                    sum = sum + out->values[static_cast<size_t>(e)];
                }
            }
        });
    } else {
        // every entry log2(y + p) or y + p (y = x / sf, 0 for the implicit zeros)
        std::vector<double>& dense = out->matrix;
        dense.resize(static_cast<size_t>(n_genes * n_cells));
        const double p = norm.pseudo_count;
        parallel_ranges(n_cells, threads, kRowsPerThread, [&](int64_t c0, int64_t c1) {
            for (int64_t c = c0; c < c1; ++c) {
                const double sf = size_factors[c];
                const double implicit = norm.method == NormMethod::log ? elem::log2_ref(0.0 + p, kFused) : 0.0 + p;
                for (int64_t g = 0; g < n_genes; ++g) dense[static_cast<size_t>(g * n_cells + c)] = implicit;
                for (int64_t e = counts.row_ptr[c]; e < counts.row_ptr[c + 1]; ++e) {
                    const double y = counts.value[e] / sf;
                    dense[static_cast<size_t>(counts.col[e] * n_cells + c)] =
                        norm.method == NormMethod::log ? elem::log2_ref(y + p, kFused) : y + p;
                }
            }
        });
        for (int64_t g = 0; g < n_genes; ++g) {
            double s = 0.0;
            for (int64_t c = 0; c < n_cells; ++c) s = s + dense[static_cast<size_t>(g * n_cells + c)];
            row_sums[static_cast<size_t>(g)] = s;
        }
    }
    out->kept = kept_genes(settings, n_genes, [&](int64_t g) { return row_sums[static_cast<size_t>(g)]; });
}

// The kept matrix of the sparse path from the normalized values, or, with the kept genes given, from the values of
// their entries formed as it is built (the same operations).
SparseCellsByGenes kept_matrix(const Counts& counts, const double* size_factors, const PreprocessSettings& settings,
                               const Normalization& norm, const NormalizedCounts& normalized,
                               const std::vector<int64_t>& kept, int64_t threads) {
    if (settings.kept_given) {
        return cells_by_kept_genes(counts, [&](int64_t e, int64_t c) {
            return normalized_sparse(counts.value[e], size_factors[c], norm.method,
                                     [](double v) { return elem::log2_ref(v, kFused); });
        }, kept, threads);
    }
    return cells_by_kept_genes(counts, [&](int64_t e, int64_t) { return normalized.values[static_cast<size_t>(e)]; },
                               kept, threads);
}

// ---------------------------------------------------------------- host memory plan

// A count of bytes with its digits grouped by three (1,234,567), as the refusals of the CUDA path state them.
std::string grouped_bytes(int64_t value) {
    std::string digits = std::to_string(value < 0 ? 0 : value), out;
    const int lead = static_cast<int>(digits.size() % 3);
    for (size_t i = 0; i < digits.size(); ++i) {
        if (i > 0 && (static_cast<int>(i) - lead) % 3 == 0) out += ',';
        out += digits[i];
    }
    return out;
}

// An upper bound of the host memory of preprocess_cds (bytes) before any work: the largest of its phases, with the
// counts of the kept rows (use_genes, duplicates counted again, or all genes) as the bound of the kept genes and of
// the entries of the kept matrix.
//   sparse   normalization and gene sums (the normalized values); the kept matrix in both compressed forms (with the
//            normalized values); the truncated SVD (the forms, the statistics or the TF-IDF sums, both bases and the
//            bases of a restart, the small SVD, the start or a random draw, U and V); the results with their copies;
//   dense    the genes x cells matrix and the copy of its kept rows; for LSI the compressed forms of the TF-IDF matrix
//            (its entries bounded by n_cells x kept rows) with the copy; the SVD (the dense matrix or the forms, the
//            bases and the products of a restart, the small SVD, U and V); the results.
// The normalized values (sparse) or the dense matrix stay held to the end with return_details (and are copied into a
// tensor at the return). Each host thread of the call adds its stack, its allocation arena and the packed panels of
// the DGEMM pieces that it computes.
int64_t host_need(const Counts& counts, const PreprocessSettings& settings, const Normalization& norm) {
    const int64_t m = counts.n_cells, g = counts.n_genes, nnz = counts.row_ptr[m];
    std::vector<int64_t> per_gene(static_cast<size_t>(g), 0);
    for (int64_t e = 0; e < nnz; ++e) ++per_gene[static_cast<size_t>(counts.col[e])];
    int64_t rows = 0, entries = 0;
    if (settings.use_genes_given) {
        rows = static_cast<int64_t>(settings.use_genes.size());
        for (const int64_t gene : settings.use_genes) entries += per_gene[static_cast<size_t>(gene)];
    } else {
        rows = g;
        entries = nnz;
    }
    const bool lsi = settings.method == ReductionMethod::lsi, details = settings.keep_details;
    const int64_t smaller = std::min(m, rows);
    const int64_t w = std::max<int64_t>(1, std::min<int64_t>(std::min(settings.num_dim, smaller) + 7, smaller));
    const int64_t k = std::max<int64_t>(1, std::min(settings.num_dim, smaller - 1)), n = rows;
    const int64_t kept = 8 * rows;
    const int64_t factors = 8 * g + 8 * (g + 1);   // the count of each gene and the positions of the kept rows
    const int64_t svd_out = 8 * (m * k + n * k);
    const int64_t results = host_result_bytes(m, n, k, details, lsi);
    const int64_t small = host_small_svd_bytes(w) + 8 * std::max(m, n);
    const int64_t statistics = lsi ? 8 * (m + 2 * n) : (settings.scaling ? 16 * n : 0);
    const int64_t sparse_bases = 8 * (2 * n * w + 2 * m * w + 2 * n + w);
    int64_t need = 0;
    if (!norm.dense) {
        const int64_t values = 8 * nnz;
        const int64_t forms = 24 * entries + 8 * (n + 1) + 8 * (m + 1) + 8 * m;
        const int64_t held = details ? values : 0;
        const int64_t phase1 = values + 8 * g + kept;
        const int64_t phase2 = values + factors + forms + kept;
        const int64_t phase3 = held + forms + statistics + sparse_bases + small + svd_out + kept;
        const int64_t phase4 = 2 * held + svd_out + results + (lsi ? 8 * (m * k + k * k) : 0);
        need = std::max(std::max(phase1, phase2), std::max(phase3, phase4));
    } else {
        const int64_t matrix = 8 * g * m, copy = 8 * m * rows;
        const int64_t held = details ? matrix : 0;
        const int64_t phase1 = matrix + 8 * g + kept;
        const int64_t phase2 = matrix + copy + 8 * m + kept;
        int64_t phase3 = 0;
        if (lsi) {
            const int64_t forms = 24 * m * rows + 8 * (n + 1) + 8 * (2 * m + 1);
            const int64_t building = held + copy + forms + statistics + kept;
            const int64_t solving = held + forms + statistics + sparse_bases + small + svd_out + kept;
            phase3 = std::max(building, solving);
        } else {
            const int64_t dense_bases = 8 * (n * w + m * w + 2 * n + std::max(m, n) + w) + 8 * (n + m) * w;
            phase3 = held + copy + statistics + dense_bases + small + svd_out + kept;
        }
        const int64_t phase4 = 2 * held + svd_out + results + (lsi ? 8 * (m * k + k * k) : 0);
        need = std::max(std::max(phase1, phase2), std::max(phase3, phase4));
    }
    // the host threads of the call: the stack and the arena of each, and the packed panel of A (192 x w values) of
    // the pieces of DGEMM that it computes; and the blocks that the C library keeps after the call frees them (glibc
    // serves blocks below its mmap threshold, at most 32 MiB, from its heap and gives free heap back only beyond twice
    // that threshold): twice the vectors of the cells (8 bytes for each), within 64 MiB (200,000 x 400 at one thread
    // peaked within 0.2 percent of the plan without it)
    // (576 KiB for each thread beside its panel: the anonymous and kernel memory of a cgroup grew by 590 to 640 KB for
    // each thread that a call started; at least 12 MiB for the threads, with the small blocks of the call: on one
    // thread the anonymous and kernel memory of 60,000 x 400 LSI peaked 4.9 to 9.6 MB above its blocks of 256 KiB or
    // more). The page tables of these pages (8 bytes for each page of 4 KiB, which a cgroup counts as kernel memory)
    // come on top.
    const int64_t threads = std::max<int64_t>(1, settings.threads);
    const int64_t retention = std::min<int64_t>(int64_t{64} << 20, 2 * 8 * (std::max(m, rows) + 1));
    const int64_t thread_bytes = std::max<int64_t>(int64_t{12} << 20, threads * (int64_t{576} << 10));
    const int64_t pages = need + thread_bytes + threads * 8 * 192 * w + retention;
    return pages + pages / 512;
}

// out_of_memory with a message when the host memory that is available now (when known) does not hold host_need
// (with the size factors made in the call: their temporaries, 40 bytes per cell, before the step, and the size factors
// with the totals, 16 bytes per cell, held through it). The binding checks it before the size factors; the step checks
// it again unless settings.host_plan_checked.
Status check_host_room(const Counts& counts, const PreprocessSettings& settings, const Normalization& norm,
                       Diagnostics* diagnostics, bool size_factors_in_call = false) {
    const int64_t room = host_memory::available_host_bytes();
    if (room < 0) return Status::ok;
    int64_t need = host_need(counts, settings, norm);
    if (size_factors_in_call) need = std::max(40 * counts.n_cells, need + 16 * counts.n_cells);
    if (need <= room) return Status::ok;
    if (diagnostics)
        diagnostics->message = "preprocess_cds on the CPU needs " + grouped_bytes(need) + " bytes of host memory, and " +
                               grouped_bytes(room) + " bytes are available";
    return Status::out_of_memory;
}

// The checks of preprocess_cds before any work.
Status check_call(const Counts& counts, const double* size_factors, const PreprocessSettings& settings,
                  Diagnostics* diagnostics) {
    auto fail = [&](const std::string& why) {
        if (diagnostics) diagnostics->message = why;
        return Status::invalid_argument;
    };
    if (counts.n_genes == 0) return fail("the counts hold no genes");
    if (size_factors != nullptr)
        for (int64_t c = 0; c < counts.n_cells; ++c)
            if (std::isnan(size_factors[c])) return fail("one or more cells have a size factor of NaN");
    for (const int64_t g : settings.use_genes)
        if (g < 0 || g >= counts.n_genes) return fail("use_genes names a gene outside the counts");
    // (fewer than 2 cells or rows to keep: the truncated SVD cannot run, whatever the values)
    const int64_t rows = settings.use_genes_given ? static_cast<int64_t>(settings.use_genes.size()) : counts.n_genes;
    if (counts.n_cells < 2 || rows < 2)
        return fail("the truncated SVD needs at least 2 cells and 2 kept genes (genes whose normalized values have a "
                    "finite non-zero sum); got " + std::to_string(counts.n_cells) + " cell(s) and at most " +
                    std::to_string(rows) + " kept gene(s)");
    return Status::ok;
}

// The kept genes x cells matrix of LSI (n_kept rows of n_cells values) from the dense normalized matrix.
std::vector<double> kept_rows(const std::vector<double>& dense, const std::vector<int64_t>& kept, int64_t n_cells) {
    std::vector<double> rows(static_cast<size_t>(kept.size()) * static_cast<size_t>(n_cells));
    for (size_t j = 0; j < kept.size(); ++j)
        std::memcpy(rows.data() + j * n_cells, dense.data() + kept[j] * n_cells, sizeof(double) * n_cells);
    return rows;
}

// The cells x kept genes matrix in both compressed forms from the kept genes x cells dense matrix: the values other
// than 0 (as the conversion of the dense TF-IDF matrix to a sparse one drops the others).
SparseCellsByGenes sparse_from_rows(const std::vector<double>& rows, int64_t n_kept, int64_t n_cells) {
    SparseCellsByGenes a;
    a.m = n_cells;
    a.n = n_kept;
    a.col_ptr.assign(static_cast<size_t>(n_kept + 1), 0);
    a.row_ptr.assign(static_cast<size_t>(n_cells + 1), 0);
    for (int64_t j = 0; j < n_kept; ++j) {
        int64_t count = 0;
        for (int64_t c = 0; c < n_cells; ++c)
            if (rows[static_cast<size_t>(j * n_cells + c)] != 0.0) {
                ++count;
                ++a.row_ptr[static_cast<size_t>(c + 1)];
            }
        a.col_ptr[static_cast<size_t>(j + 1)] = a.col_ptr[static_cast<size_t>(j)] + count;
    }
    for (int64_t c = 0; c < n_cells; ++c) a.row_ptr[static_cast<size_t>(c + 1)] += a.row_ptr[static_cast<size_t>(c)];
    const int64_t nnz = a.col_ptr[static_cast<size_t>(n_kept)];
    a.col_cell.resize(static_cast<size_t>(nnz));
    a.col_value.resize(static_cast<size_t>(nnz));
    a.row_gene.resize(static_cast<size_t>(nnz));
    a.row_value.resize(static_cast<size_t>(nnz));
    std::vector<int64_t> fill(a.row_ptr.begin(), a.row_ptr.end() - 1);
    int64_t at = 0;
    for (int64_t j = 0; j < n_kept; ++j)
        for (int64_t c = 0; c < n_cells; ++c) {
            const double v = rows[static_cast<size_t>(j * n_cells + c)];
            if (v == 0.0) continue;
            a.col_cell[static_cast<size_t>(at)] = static_cast<int32_t>(c);
            a.col_value[static_cast<size_t>(at)] = v;
            ++at;
            const int64_t r = fill[static_cast<size_t>(c)]++;
            a.row_gene[static_cast<size_t>(r)] = static_cast<int32_t>(j);
            a.row_value[static_cast<size_t>(r)] = v;
        }
    return a;
}

// The dense cells x kept genes matrix (column-major) of a sparse one, for the full SVD.
std::vector<double> dense_of(const SparseCellsByGenes& a) {
    std::vector<double> dense(static_cast<size_t>(a.m * a.n), 0.0);
    for (int64_t j = 0; j < a.n; ++j)
        for (int64_t e = a.col_ptr[static_cast<size_t>(j)]; e < a.col_ptr[static_cast<size_t>(j + 1)]; ++e)
            dense[static_cast<size_t>(a.col_cell[static_cast<size_t>(e)] + j * a.m)] = a.col_value[static_cast<size_t>(e)];
    return dense;
}

}  // namespace

// ---------------------------------------------------------------- public functions

void sparse_left(const int64_t* ptr, const int32_t* gene, const double* value, int64_t m, int64_t n, const double* x,
                 const double* spread, const double* center, int64_t threads, double* scaled, double* y) {
    if (spread != nullptr) {
        for (int64_t g = 0; g < n; ++g) scaled[g] = x[g] / spread[g];
        x = scaled;
    }
    entry_balanced(ptr, m, threads, [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i) {
            double acc = 0.0;
            for (int64_t e = ptr[i]; e < ptr[i + 1]; ++e) acc = acc + value[e] * x[gene[e]];
            y[i] = acc;
        }
    });
    if (center != nullptr) {
        const int len = as_int(n), unit = 1;
        const double offset = tnx_ob033::ddot(&len, x, &unit, center, &unit);
        for (int64_t i = 0; i < m; ++i) y[i] = y[i] - offset;
    }
}

void sparse_right(const int64_t* ptr, const int32_t* cell, const double* value, int64_t m, int64_t n, const double* z,
                  const double* spread, const double* center, int64_t threads, double* f) {
    entry_balanced(ptr, n, threads, [&](int64_t g0, int64_t g1) {
        for (int64_t g = g0; g < g1; ++g) {
            double acc = 0.0;
            for (int64_t e = ptr[g]; e < ptr[g + 1]; ++e) acc = acc + value[e] * z[cell[e]];
            acc = 0.0 + acc;
            if (spread != nullptr) acc = acc / spread[g];
            f[g] = acc;
        }
    });
    if (center != nullptr) {
        double weight = 0.0;
        for (int64_t i = 0; i < m; ++i) weight = weight + z[i];
        for (int64_t g = 0; g < n; ++g)
            f[g] = spread != nullptr ? f[g] - ((weight * center[g]) / spread[g]) : f[g] - weight * center[g];
    }
}

void basis_orthogonalize(const double* block, int64_t rows, int64_t cols, double* y, int64_t threads) {
    std::vector<double> h;
    gram_schmidt(block, rows, cols, y, &h, threads);
}

void basis_times(int64_t rows, int64_t cols, int64_t depth, const double* m, const double* r, bool transposed,
                 double* out, int64_t threads) {
    times_small(rows, cols, depth, m, r, transposed, out, threads);
}

namespace {
// The rows of a piece of the in-place product (its work: rows x cols values for each thread).
constexpr int64_t kInPlaceRows = 4096;
}  // namespace

void basis_times_in_place(int64_t rows, int64_t cols, int64_t depth, double* m, const double* r, bool transposed,
                          int64_t threads, std::vector<double>* work) {
    if (rows < 1 || cols < 1) return;
    if (!tnx_ob033::dgemm_nn_takes_driver(rows, cols, depth)) {
        std::vector<double> c(static_cast<size_t>(rows * cols));
        times_small(rows, cols, depth, m, r, transposed, c.data(), 1);
        std::memcpy(m, c.data(), sizeof(double) * rows * cols);
        return;
    }
    // (the driver packs op(R) alike for "N" and "T": the explicit transpose gives the same products)
    std::vector<double> rhs(static_cast<size_t>(depth * cols));
    for (int64_t j = 0; j < cols; ++j)
        for (int64_t l = 0; l < depth; ++l)
            rhs[static_cast<size_t>(l + j * depth)] = transposed ? r[j + l * depth] : r[l + j * depth];
    // pieces of rows, each worker over a range of them with its own part of the work (made by the calling thread, so
    // that the workers allocate nothing)
    const int64_t pieces = (rows + kInPlaceRows - 1) / kInPlaceRows;
    const int64_t workers = std::min(std::max<int64_t>(1, threads), pieces);
    const size_t need = static_cast<size_t>(workers * kInPlaceRows * cols);
    if (work->size() < need) {
        // (the exact size, the smaller one freed first: a vector that grows would double its capacity)
        std::vector<double>().swap(*work);
        work->resize(need);
    }
    double* parts = work->data();
    run_units(workers, workers, [&](int64_t worker) {
        double* part = parts + worker * kInPlaceRows * cols;
        for (int64_t u = pieces * worker / workers; u < pieces * (worker + 1) / workers; ++u) {
            const int64_t r0 = u * kInPlaceRows, r1 = std::min(rows, r0 + kInPlaceRows), count = r1 - r0;
            tnx_ob033::dgemm_nn_part(rows, cols, depth, 1.0, m + r0, rows, rhs.data(), depth, part, count, r0, r1, 0,
                                     cols, 0, depth);
            for (int64_t j = 0; j < cols; ++j)
                std::memcpy(m + r0 + j * rows, part + j * count, sizeof(double) * count);
        }
    });
}

int64_t basis_times_in_place_work(int64_t rows, int64_t cols, int64_t depth, int64_t threads) {
    if (rows < 1 || cols < 1 || !tnx_ob033::dgemm_nn_takes_driver(rows, cols, depth)) return 0;
    const int64_t pieces = (rows + kInPlaceRows - 1) / kInPlaceRows;
    return std::min(std::max<int64_t>(1, threads), pieces) * kInPlaceRows * cols;
}

int64_t basis_times_in_place_bytes(int64_t rows, int64_t cols, int64_t depth, int64_t threads) {
    if (rows < 1 || cols < 1) return 0;
    if (!tnx_ob033::dgemm_nn_takes_driver(rows, cols, depth)) return 8 * rows * cols;
    const int64_t pieces = (rows + kInPlaceRows - 1) / kInPlaceRows;
    return 8 * depth * cols + std::min(std::max<int64_t>(1, threads), pieces) * 8 * kInPlaceRows * cols;
}

int projected_svd(int64_t w, const std::vector<double>& b, std::vector<double>* sv, std::vector<double>* u,
                  std::vector<double>* vt) {
    std::vector<double> input(b);
    sv->assign(static_cast<size_t>(w), 0.0);
    u->assign(static_cast<size_t>(w * w), 0.0);
    vt->assign(static_cast<size_t>(w * w), 0.0);
    std::vector<int> pivots(static_cast<size_t>(8 * w));
    const int64_t workspace = 7 * w * (w + 1);
    if (w > kLargestWorkingDimension || workspace > std::numeric_limits<int>::max()) return -12;
    int size = static_cast<int>(workspace);
    std::vector<double> work(static_cast<size_t>(workspace));
    const char job = 'S';
    const int wi = as_int(w);
    int info = 0;
    tnx_ob033::dgesdd(&job, &wi, &wi, input.data(), &wi, sv->data(), u->data(), &wi, vt->data(), &wi, work.data(), &size,
                      pivots.data(), &info, 1);
    return info;
}

Status check_counts(const Counts& counts, Diagnostics* diagnostics) {
    auto fail = [&](const std::string& why) {
        if (diagnostics) diagnostics->message = why;
        return Status::invalid_argument;
    };
    if (counts.row_ptr == nullptr || counts.n_cells < 0 || counts.n_genes < 0) return Status::invalid_argument;
    if (counts.n_cells > std::numeric_limits<int32_t>::max() || counts.n_genes > std::numeric_limits<int32_t>::max())
        return fail("the counts may hold at most 2**31 - 1 cells and genes");
    if (counts.row_ptr[0] != 0) return fail("the row pointers of the counts must start at 0");
    // every row pointer first (non-decreasing from 0, so within [0, row_ptr[n_cells]], the stored entries), then the
    // entries
    for (int64_t c = 0; c < counts.n_cells; ++c)
        if (counts.row_ptr[c + 1] < counts.row_ptr[c]) return fail("the row pointers of the counts must not decrease");
    for (int64_t c = 0; c < counts.n_cells; ++c) {
        const int64_t e0 = counts.row_ptr[c], e1 = counts.row_ptr[c + 1];
        for (int64_t e = e0; e < e1; ++e) {
            const int32_t g = counts.col[e];
            if (g < 0 || g >= counts.n_genes) return fail("a gene index of the counts is outside the genes");
            if (e > e0 && g <= counts.col[e - 1])
                return fail("the genes of a cell must be strictly increasing in the stored entries (sorted, no "
                            "duplicates)");
            if (!std::isfinite(counts.value[e])) return fail("the counts must be finite");
        }
    }
    return Status::ok;
}

double geometric_mean_divisor(const double* logs, int64_t n) {
    return elem::exp_ref(reference_mean(logs, n), kFused);
}

Status estimate_size_factors(const Counts& counts, bool round_exprs, SizeFactorMethod method, int64_t threads,
                             SizeFactorResult* out, Diagnostics* diagnostics) {
    if (out == nullptr) return Status::invalid_argument;
    try {
        const int64_t n = counts.n_cells;
        std::vector<double> plain(static_cast<size_t>(n)), totals(static_cast<size_t>(n));
        parallel_ranges(n, threads, kRowsPerThread, [&](int64_t c0, int64_t c1) {
            for (int64_t c = c0; c < c1; ++c) {
                double raw = 0.0, rounded = 0.0;
                for (int64_t e = counts.row_ptr[c]; e < counts.row_ptr[c + 1]; ++e) {
                    raw = raw + counts.value[e];
                    rounded = rounded + (round_exprs ? round_count(counts.value[e]) : counts.value[e]);
                }
                plain[static_cast<size_t>(c)] = raw;
                totals[static_cast<size_t>(c)] = rounded;
            }
        });
        out->empty_cells.clear();
        for (int64_t c = 0; c < n; ++c)
            if (plain[static_cast<size_t>(c)] == 0.0) out->empty_cells.push_back(c);
        if (!out->empty_cells.empty()) {
            if (diagnostics) {
                std::string list;
                for (size_t i = 0; i < out->empty_cells.size() && i < 10; ++i)
                    list += (i ? ", " : "") + std::to_string(out->empty_cells[i]);
                if (out->empty_cells.size() > 10) list += ", ...";
                diagnostics->message = std::to_string(out->empty_cells.size()) +
                                       " cell(s) have no counts (zero-based cells " + list +
                                       "); their size factors are not defined. Remove them first";
            }
            return Status::invalid_argument;
        }
        std::vector<double> logs(static_cast<size_t>(n));
        for (int64_t c = 0; c < n; ++c) logs[static_cast<size_t>(c)] = elem::log_ref(totals[static_cast<size_t>(c)], kFused);
        std::vector<double> numerators = method == SizeFactorMethod::mean_geometric_mean_total ? totals : logs;
        if (method == SizeFactorMethod::mean_geometric_mean_log_total)
            for (int64_t c = 0; c < n; ++c) logs[static_cast<size_t>(c)] = elem::log_ref(logs[static_cast<size_t>(c)], kFused);
        const double divisor = geometric_mean_divisor(logs.data(), n);
        out->size_factors.resize(static_cast<size_t>(n));
        for (int64_t c = 0; c < n; ++c) {
            const double sf = numerators[static_cast<size_t>(c)] / divisor;
            out->size_factors[static_cast<size_t>(c)] = std::isnan(sf) ? 1.0 : sf;
        }
        out->totals = std::move(totals);
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::out_of_memory;
    }
}

Normalization normalization_of(const PreprocessSettings& settings) {
    Normalization n;
    n.method = settings.norm_method;
    switch (settings.norm_method) {
        case NormMethod::log:
            n.pseudo_count = settings.pseudo_count_given ? settings.pseudo_count : 1.0;
            n.dense = n.pseudo_count != 1.0;
            break;
        case NormMethod::size_only:
            n.pseudo_count = settings.pseudo_count_given ? settings.pseudo_count : 0.0;
            n.dense = n.pseudo_count != 0.0;
            break;
        case NormMethod::none:
            n.pseudo_count = settings.pseudo_count_given ? settings.pseudo_count : 0.0;
            n.dense = false;
            break;
    }
    return n;
}

Status svd_dimensions(int64_t num_dim, int64_t n_cells, int64_t n_kept, int64_t* k, int64_t* w,
                      Diagnostics* diagnostics) {
    if (n_kept < 2 || n_cells < 2) {
        if (diagnostics)
            diagnostics->message = "the truncated SVD needs at least 2 cells and 2 kept genes (genes whose normalized "
                                   "values have a finite non-zero sum); got " +
                                   std::to_string(n_cells) + " cell(s) and " + std::to_string(n_kept) + " kept gene(s)";
        return Status::invalid_argument;
    }
    const int64_t smaller = std::min(n_cells, n_kept);
    *k = std::min(num_dim, smaller - 1);
    *w = *k + 7;
    if (*w >= smaller) *w = smaller;
    if (*w > kLargestWorkingDimension) {
        if (diagnostics)
            diagnostics->message = "num_dim = " + std::to_string(num_dim) + " gives " + std::to_string(*k) +
                                   " components and a working dimension of " + std::to_string(*w) +
                                   " for the truncated SVD, above its largest working dimension " +
                                   std::to_string(kLargestWorkingDimension) +
                                   " (the workspace of the small SVD of every restart, 7 w (w + 1) values, is counted "
                                   "in 32-bit integers); use num_dim <= " +
                                   std::to_string(kLargestWorkingDimension - 7);
        return Status::invalid_argument;
    }
    if (diagnostics && static_cast<double>(*k) >= 0.5 * static_cast<double>(smaller))
        diagnostics->warnings.push_back("preprocess_cds: " + std::to_string(*k) + " components are at least half of the " +
                                        std::to_string(smaller) +
                                        " singular values of the matrix; a full SVD would serve as well");
    return Status::ok;
}

void assemble_results(const std::vector<double>& d, const std::vector<double>& U, const std::vector<double>& V,
                      int64_t n_cells, int64_t n_kept, int64_t k, bool keep_details, PreprocessResult* out) {
    out->k = k;
    out->singular_values = d;
    out->pca.resize(static_cast<size_t>(n_cells * k));
    for (int64_t i = 0; i < n_cells; ++i)
        for (int64_t q = 0; q < k; ++q)
            out->pca[static_cast<size_t>(i * k + q)] = U[static_cast<size_t>(i + q * n_cells)] * d[static_cast<size_t>(q)];
    out->rotation.resize(static_cast<size_t>(n_kept * k));
    for (int64_t g = 0; g < n_kept; ++g)
        for (int64_t q = 0; q < k; ++q)
            out->rotation[static_cast<size_t>(g * k + q)] = V[static_cast<size_t>(g + q * n_kept)];
    const double root = std::sqrt(std::max(1.0, static_cast<double>(n_cells - 1)));
    out->sdev.resize(static_cast<size_t>(k));
    for (int64_t q = 0; q < k; ++q) out->sdev[static_cast<size_t>(q)] = d[static_cast<size_t>(q)] / root;
    Wide total(0.0);
    for (int64_t q = 0; q < k; ++q)
        total = total + Wide(out->sdev[static_cast<size_t>(q)] * out->sdev[static_cast<size_t>(q)]);
    const double variance = static_cast<double>(total);
    out->prop_var_expl.resize(static_cast<size_t>(k));
    for (int64_t q = 0; q < k; ++q)
        out->prop_var_expl[static_cast<size_t>(q)] =
            (out->sdev[static_cast<size_t>(q)] * out->sdev[static_cast<size_t>(q)]) / variance;
    if (keep_details) {
        out->left_vectors.resize(static_cast<size_t>(n_cells * k));
        for (int64_t i = 0; i < n_cells; ++i)
            for (int64_t q = 0; q < k; ++q)
                out->left_vectors[static_cast<size_t>(i * k + q)] = U[static_cast<size_t>(i + q * n_cells)];
    }
}

std::string zero_scale_message(const std::vector<int64_t>& genes) {
    std::string list;
    for (size_t i = 0; i < genes.size() && i < 10; ++i) list += (i ? ", " : "") + std::to_string(genes[i]);
    if (genes.size() > 10) list += ", ...";
    return std::to_string(genes.size()) +
           " kept gene(s) have the same normalized value in every cell (zero standard deviation; zero-based genes " +
           list + "), so the scaled matrix is not defined. Remove them (use_genes) or use scaling=False";
}

Status preprocess_pca(const Counts& counts, const double* size_factors, const PreprocessSettings& settings,
                      PreprocessResult* out, Diagnostics* diagnostics) {
    if (out == nullptr || size_factors == nullptr || settings.num_dim < 1) return Status::invalid_argument;
    auto fail = [&](Status status, const std::string& why) {
        if (diagnostics) diagnostics->message = why;
        return status;
    };
    try {
        const int64_t n_cells = counts.n_cells;
        const int64_t threads = std::max<int64_t>(1, settings.threads);
        Status status = check_call(counts, size_factors, settings, diagnostics);
        if (status != Status::ok) return status;
        const Normalization norm = normalization_of(settings);
        if (!settings.host_plan_checked) {
            status = check_host_room(counts, settings, norm, diagnostics);
            if (status != Status::ok) return status;
        }
        // the state of set.seed(2016)
        reference_rng::RngState rng;
        if (reference_rng::RngState::from_seed(2016, &rng) != Status::ok) return Status::internal_error;
        out->method = ReductionMethod::pca;
        out->n_cells = n_cells;
        out->dense = norm.dense;
        NormalizedCounts normalized;
        normalize_counts(counts, size_factors, settings, norm, threads, &normalized);
        out->genes_kept = std::move(normalized.kept);
        const int64_t n_kept = static_cast<int64_t>(out->genes_kept.size());
        int64_t k = 0, w = 0;
        status = svd_dimensions(settings.num_dim, n_cells, n_kept, &k, &w, diagnostics);
        if (status != Status::ok) return status;
        SvdOutcome svd;
        std::vector<double> center, spread;
        if (!norm.dense) {
            // ---- sparse path
            const SparseCellsByGenes a = kept_matrix(counts, size_factors, settings, norm, normalized, out->genes_kept,
                                                     threads);
            if (settings.keep_details && !settings.kept_given) out->normalized = std::move(normalized.values);
            normalized = NormalizedCounts();
            if (settings.scaling) {
                column_statistics(a, threads, &center, &spread);
                std::vector<int64_t> flat;
                for (int64_t j = 0; j < n_kept; ++j)
                    if (spread[static_cast<size_t>(j)] == 0.0) flat.push_back(out->genes_kept[static_cast<size_t>(j)]);
                if (!flat.empty()) return fail(Status::invalid_argument, zero_scale_message(flat));
            }
            out->n_kept = n_kept;
            out->k = k;
            out->w = w;
            if (std::min(n_cells, n_kept) < 6) {
                // the full SVD of the dense centered and scaled matrix (no random draws)
                std::vector<double> dense = dense_of(a);
                if (settings.scaling)
                    for (int64_t j = 0; j < n_kept; ++j) {
                        const double s = spread[static_cast<size_t>(j)];
                        const double shift = center[static_cast<size_t>(j)] / s;
                        for (int64_t i = 0; i < n_cells; ++i) {
                            double& v = dense[static_cast<size_t>(i + j * n_cells)];
                            v = v / s;
                            v = v - shift;
                        }
                    }
                status = full_svd(std::move(dense), n_cells, n_kept, k, &svd.d, &svd.U, &svd.V, diagnostics);
                if (status != Status::ok) return status;
                out->tiny = true;
            } else {
                HostSparseOps ops(a, settings.scaling ? center.data() : nullptr,
                                  settings.scaling ? spread.data() : nullptr, w, threads);
                SvdControl control;
                control.k = k;
                control.w = w;
                status = lanczos_svd(ops, n_cells, n_kept, control, &rng, &svd, diagnostics);
                if (status != Status::ok) return status;
            }
        } else {
            // ---- dense path: the cells x kept genes matrix, column-major
            std::vector<double> a = kept_rows(normalized.matrix, out->genes_kept, n_cells);
            if (settings.keep_details) out->normalized = std::move(normalized.matrix);
            normalized = NormalizedCounts();
            if (settings.scaling) {
                dense_statistics(a, n_cells, n_kept, threads, &center, &spread);
                std::vector<int64_t> flat;
                for (int64_t j = 0; j < n_kept; ++j)
                    if (spread[static_cast<size_t>(j)] == 0.0) flat.push_back(out->genes_kept[static_cast<size_t>(j)]);
                if (!flat.empty()) return fail(Status::invalid_argument, zero_scale_message(flat));
            }
            out->n_kept = n_kept;
            out->k = k;
            out->w = w;
            if (std::min(n_cells, n_kept) < 6) {
                if (settings.scaling)
                    for (int64_t j = 0; j < n_kept; ++j) {
                        const double s = spread[static_cast<size_t>(j)];
                        const double shift = center[static_cast<size_t>(j)] / s;
                        for (int64_t i = 0; i < n_cells; ++i) {
                            double& v = a[static_cast<size_t>(i + j * n_cells)];
                            v = v / s;
                            v = v - shift;
                        }
                    }
                status = full_svd(std::move(a), n_cells, n_kept, k, &svd.d, &svd.U, &svd.V, diagnostics);
                if (status != Status::ok) return status;
                out->tiny = true;
            } else {
                DenseSvd dense_svd(a, n_cells, n_kept, settings.scaling ? center.data() : nullptr,
                                   settings.scaling ? spread.data() : nullptr, w);
                SvdControl control;
                control.k = k;
                control.w = w;
                status = dense_svd.run(control, &rng, &svd, diagnostics);
                if (status != Status::ok) return status;
            }
        }
        if (settings.scaling) {
            out->center = std::move(center);
            out->scale = std::move(spread);
        }
        out->restarts = svd.restarts;
        out->products = svd.products;
        out->converged = out->tiny || svd.converged;
        if (settings.keep_details) out->start_vector = svd.start;
        assemble_results(svd.d, svd.U, svd.V, n_cells, out->n_kept, k, settings.keep_details, out);
        out->rng_state.resize(reference_rng::kStateWords);
        rng.to_vector(out->rng_state.data());
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::out_of_memory;
    }
}

Status check_arguments(const Counts& counts, const double* size_factors, const PreprocessSettings& settings,
                       Diagnostics* diagnostics) {
    return check_call(counts, size_factors, settings, diagnostics);
}

int64_t host_plan_bytes(const Counts& counts, const PreprocessSettings& settings, bool size_factors_in_call) {
    const int64_t need = host_need(counts, settings, normalization_of(settings));
    return size_factors_in_call ? std::max(40 * counts.n_cells, need + 16 * counts.n_cells) : need;
}

Status check_host_plan(const Counts& counts, const PreprocessSettings& settings, bool size_factors_in_call,
                       Diagnostics* diagnostics) {
    try {
        return check_host_room(counts, settings, normalization_of(settings), diagnostics, size_factors_in_call);
    } catch (const std::bad_alloc&) {
        return Status::out_of_memory;
    }
}

Status check_size_factor_room(const Counts& counts, Diagnostics* diagnostics) {
    const int64_t room = host_memory::available_host_bytes();
    const int64_t need = 40 * counts.n_cells;
    if (room < 0 || need <= room) return Status::ok;
    if (diagnostics)
        diagnostics->message = "estimate_size_factors on the CPU needs " + grouped_bytes(need) +
                               " bytes of host memory, and " + grouped_bytes(room) + " bytes are available";
    return Status::out_of_memory;
}

int64_t host_small_svd_bytes(int64_t w) {
    // b, its copy for DGESDD, u and vt (w x w each), the workspace of 7 w (w + 1) values, 8 w integers, and the
    // singular values with the vectors of the acceptance test
    return 8 * (11 * w * w + 7 * w) + 4 * 8 * w + 8 * 4 * w;
}

int64_t host_result_bytes(int64_t n_cells, int64_t n_kept, int64_t k, bool keep_details, bool lsi) {
    int64_t bytes = 8 * (n_cells * k + n_kept * k + 4 * k + 3 * n_kept) + 4 * reference_rng::kStateWords;
    if (lsi) bytes += 8 * (n_cells + n_kept);
    if (keep_details) bytes += 8 * (n_cells * k + n_kept);
    return 2 * bytes;   // the vectors of the result and their copies into tensors
}

Status lsi_frequencies(int64_t n_cells, const std::vector<double>& cell_sums, const std::vector<double>& gene_cells,
                       std::vector<double>* idf, Diagnostics* diagnostics) {
    int64_t empty = 0, first = -1;
    for (int64_t c = 0; c < n_cells; ++c) {
        const double s = cell_sums[static_cast<size_t>(c)];
        if (s == 0.0 || std::isnan(s)) {
            if (first < 0) first = c;
            ++empty;
        }
    }
    if (empty > 0) {
        if (diagnostics)
            diagnostics->message = std::to_string(empty) + " cell(s) have kept normalized values that sum to 0 (or to "
                                   "NaN; zero-based cell " + std::to_string(first) +
                                   "), so their term frequencies of LSI are not defined (Monocle 3 returns NaN "
                                   "results). Remove them or choose use_genes that cover them";
        return Status::invalid_argument;
    }
    const double cells = static_cast<double>(n_cells);
    idf->resize(gene_cells.size());
    int64_t bare = 0;
    for (size_t j = 0; j < gene_cells.size(); ++j) {
        (*idf)[j] = elem::log_ref(1.0 + cells / gene_cells[j], kFused);
        if (!std::isfinite((*idf)[j])) ++bare;
    }
    if (bare > 0) {
        if (diagnostics)
            diagnostics->message = std::to_string(bare) + " kept gene(s) have no positive normalized value, so their "
                                   "inverse document frequencies of LSI are not finite (Monocle 3 returns NaN results)";
        return Status::invalid_argument;
    }
    return Status::ok;
}

std::string lsi_not_finite_message(int64_t count) {
    return std::to_string(count) + " TF-IDF value(s) of LSI are not finite (log1p of a term frequency times 1e5 "
                                   "below -1, from negative normalized values; Monocle 3 returns NaN results)";
}

Status assemble_lsi_results(const std::vector<double>& d, const std::vector<double>& U, const std::vector<double>& V,
                            int64_t n_cells, int64_t n_kept, int64_t k, int64_t threads, bool keep_details,
                            PreprocessResult* out, Diagnostics* diagnostics) {
    out->k = k;
    out->singular_values = d;
    std::vector<double> scores(static_cast<size_t>(n_cells * k));
    if (k == 1) {
        // diag(d) of one value is the identity matrix of size floor(d): the product exists for 1 <= d < 2 only
        const double s = d[0];
        if (!(s >= 1.0 && s < 2.0)) {
            if (diagnostics)
                diagnostics->message = "one LSI component: Monocle 3 forms the scores as u %*% diag(d), and diag() of "
                                       "a single value d builds an identity matrix of size floor(d), so the matrix "
                                       "product has matching dimensions only for 1 <= d < 2 (here d = " +
                                       std::to_string(s) + "; R stops there with a dimension error in the matrix "
                                       "product). Use num_dim >= 2";
            return Status::invalid_argument;
        }
        const char no = 'N';
        const int mi = as_int(n_cells), one_col = 1, unit = 1;
        const double one = 1.0, zero = 0.0;
        tnx_ob033::dgemv(&no, &mi, &one_col, &one, U.data(), &mi, &one, &unit, &zero, scores.data(), &unit, 1);
    } else {
        std::vector<double> diagonal(static_cast<size_t>(k * k), 0.0);
        for (int64_t q = 0; q < k; ++q) diagonal[static_cast<size_t>(q + q * k)] = d[static_cast<size_t>(q)];
        times_small(n_cells, k, k, U.data(), diagonal.data(), false, scores.data(), threads);
    }
    out->pca.resize(static_cast<size_t>(n_cells * k));
    for (int64_t i = 0; i < n_cells; ++i)
        for (int64_t q = 0; q < k; ++q)
            out->pca[static_cast<size_t>(i * k + q)] = scores[static_cast<size_t>(i + q * n_cells)];
    out->rotation.resize(static_cast<size_t>(n_kept * k));
    for (int64_t g = 0; g < n_kept; ++g)
        for (int64_t q = 0; q < k; ++q)
            out->rotation[static_cast<size_t>(g * k + q)] = V[static_cast<size_t>(g + q * n_kept)];
    const double root = std::sqrt(std::max(1.0, static_cast<double>(n_cells - 1)));
    out->sdev.resize(static_cast<size_t>(k));
    for (int64_t q = 0; q < k; ++q) out->sdev[static_cast<size_t>(q)] = d[static_cast<size_t>(q)] / root;
    out->prop_var_expl.clear();
    if (keep_details) {
        out->left_vectors.resize(static_cast<size_t>(n_cells * k));
        for (int64_t i = 0; i < n_cells; ++i)
            for (int64_t q = 0; q < k; ++q)
                out->left_vectors[static_cast<size_t>(i * k + q)] = U[static_cast<size_t>(i + q * n_cells)];
    }
    return Status::ok;
}

Status preprocess_lsi(const Counts& counts, const double* size_factors, const PreprocessSettings& settings,
                      PreprocessResult* out, Diagnostics* diagnostics) {
    if (out == nullptr || size_factors == nullptr || settings.num_dim < 1) return Status::invalid_argument;
    try {
        const int64_t n_cells = counts.n_cells;
        const int64_t threads = std::max<int64_t>(1, settings.threads);
        Status status = check_call(counts, size_factors, settings, diagnostics);
        if (status != Status::ok) return status;
        const Normalization norm = normalization_of(settings);
        if (!settings.host_plan_checked) {
            status = check_host_room(counts, settings, norm, diagnostics);
            if (status != Status::ok) return status;
        }
        reference_rng::RngState rng;
        if (reference_rng::RngState::from_seed(2016, &rng) != Status::ok) return Status::internal_error;
        out->method = ReductionMethod::lsi;
        out->n_cells = n_cells;
        out->dense = norm.dense;
        NormalizedCounts normalized;
        normalize_counts(counts, size_factors, settings, norm, threads, &normalized);
        out->genes_kept = std::move(normalized.kept);
        const int64_t n_kept = static_cast<int64_t>(out->genes_kept.size());
        int64_t k = 0, w = 0;
        status = svd_dimensions(settings.num_dim, n_cells, n_kept, &k, &w, diagnostics);
        if (status != Status::ok) return status;
        auto log1p_of = [](double v) { return elem::log1p_ref(v, kFused); };
        std::vector<double>& cell_sums = out->cell_sums;
        std::vector<double>& gene_cells = out->gene_cells;
        std::vector<double> idf;
        SparseCellsByGenes a;
        int64_t not_finite = 0;
        if (!norm.dense) {
            // ---- the stored entries: the sums of the cells over the kept genes in their order, the cells of every
            // gene with a positive value, then x / s_c -> log1p(. 1e5) idf_g
            a = kept_matrix(counts, size_factors, settings, norm, normalized, out->genes_kept, threads);
            if (settings.keep_details && !settings.kept_given) out->normalized = std::move(normalized.values);
            normalized = NormalizedCounts();
            cell_sums.assign(static_cast<size_t>(n_cells), 0.0);
            parallel_ranges(n_cells, threads, kRowsPerThread, [&](int64_t c0, int64_t c1) {
                for (int64_t c = c0; c < c1; ++c) {
                    double s = 0.0;
                    for (int64_t e = a.row_ptr[static_cast<size_t>(c)]; e < a.row_ptr[static_cast<size_t>(c + 1)]; ++e)
                        s = s + a.row_value[static_cast<size_t>(e)];
                    cell_sums[static_cast<size_t>(c)] = s;
                }
            });
            gene_cells.assign(static_cast<size_t>(n_kept), 0.0);
            for (int64_t j = 0; j < n_kept; ++j) {
                int64_t positive = 0;
                for (int64_t e = a.col_ptr[static_cast<size_t>(j)]; e < a.col_ptr[static_cast<size_t>(j + 1)]; ++e)
                    if (a.col_value[static_cast<size_t>(e)] > 0.0) ++positive;
                gene_cells[static_cast<size_t>(j)] = static_cast<double>(positive);
            }
            status = lsi_frequencies(n_cells, cell_sums, gene_cells, &idf, diagnostics);
            if (status != Status::ok) return status;
            for (int64_t j = 0; j < n_kept; ++j)
                for (int64_t e = a.col_ptr[static_cast<size_t>(j)]; e < a.col_ptr[static_cast<size_t>(j + 1)]; ++e) {
                    double& v = a.col_value[static_cast<size_t>(e)];
                    v = lsi_value(v, cell_sums[static_cast<size_t>(a.col_cell[static_cast<size_t>(e)])],
                                  idf[static_cast<size_t>(j)], log1p_of);
                    if (!std::isfinite(v)) ++not_finite;
                }
            for (int64_t c = 0; c < n_cells; ++c)
                for (int64_t e = a.row_ptr[static_cast<size_t>(c)]; e < a.row_ptr[static_cast<size_t>(c + 1)]; ++e) {
                    double& v = a.row_value[static_cast<size_t>(e)];
                    v = lsi_value(v, cell_sums[static_cast<size_t>(c)],
                                  idf[static_cast<size_t>(a.row_gene[static_cast<size_t>(e)])], log1p_of);
                }
        } else {
            // ---- every entry of the kept genes, then the values other than 0 as a sparse matrix
            std::vector<double> rows = kept_rows(normalized.matrix, out->genes_kept, n_cells);
            if (settings.keep_details) out->normalized = std::move(normalized.matrix);
            normalized = NormalizedCounts();
            cell_sums.assign(static_cast<size_t>(n_cells), 0.0);
            for (int64_t j = 0; j < n_kept; ++j)
                for (int64_t c = 0; c < n_cells; ++c)
                    cell_sums[static_cast<size_t>(c)] = cell_sums[static_cast<size_t>(c)] +
                                                        rows[static_cast<size_t>(j * n_cells + c)];
            gene_cells.assign(static_cast<size_t>(n_kept), 0.0);
            for (int64_t j = 0; j < n_kept; ++j) {
                int64_t positive = 0;
                for (int64_t c = 0; c < n_cells; ++c)
                    if (rows[static_cast<size_t>(j * n_cells + c)] > 0.0) ++positive;
                gene_cells[static_cast<size_t>(j)] = static_cast<double>(positive);
            }
            status = lsi_frequencies(n_cells, cell_sums, gene_cells, &idf, diagnostics);
            if (status != Status::ok) return status;
            for (int64_t j = 0; j < n_kept; ++j)
                for (int64_t c = 0; c < n_cells; ++c) {
                    double& v = rows[static_cast<size_t>(j * n_cells + c)];
                    v = lsi_value(v, cell_sums[static_cast<size_t>(c)], idf[static_cast<size_t>(j)], log1p_of);
                    if (!std::isfinite(v)) ++not_finite;
                }
            a = sparse_from_rows(rows, n_kept, n_cells);
        }
        if (not_finite > 0) {
            if (diagnostics) diagnostics->message = lsi_not_finite_message(not_finite);
            return Status::invalid_argument;
        }
        out->n_kept = n_kept;
        out->k = k;
        out->w = w;
        SvdOutcome svd;
        if (std::min(n_cells, n_kept) < 6) {
            status = full_svd(dense_of(a), n_cells, n_kept, k, &svd.d, &svd.U, &svd.V, diagnostics);
            if (status != Status::ok) return status;
            out->tiny = true;
        } else {
            HostSparseOps ops(a, nullptr, nullptr, w, threads);
            SvdControl control;
            control.k = k;
            control.w = w;
            status = lanczos_svd(ops, n_cells, n_kept, control, &rng, &svd, diagnostics);
            if (status != Status::ok) return status;
        }
        out->restarts = svd.restarts;
        out->products = svd.products;
        out->converged = out->tiny || svd.converged;
        if (settings.keep_details) out->start_vector = svd.start;
        status = assemble_lsi_results(svd.d, svd.U, svd.V, n_cells, n_kept, k, threads, settings.keep_details, out,
                                      diagnostics);
        if (status != Status::ok) return status;
        out->rng_state.resize(reference_rng::kStateWords);
        rng.to_vector(out->rng_state.data());
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::out_of_memory;
    }
}

Status preprocess_cds(const Counts& counts, const double* size_factors, const PreprocessSettings& settings,
                      PreprocessResult* out, Diagnostics* diagnostics) {
    return settings.method == ReductionMethod::lsi ? preprocess_lsi(counts, size_factors, settings, out, diagnostics)
                                                   : preprocess_pca(counts, size_factors, settings, out, diagnostics);
}

}  // namespace tnx_traj::mprep
