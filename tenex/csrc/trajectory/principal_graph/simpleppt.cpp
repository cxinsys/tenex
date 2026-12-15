// SimplePPT principal-graph core.
//
// The iteration follows the control flow of calc_principal_graph, soft_assignment and
// generate_centers in Monocle 3 1.4.27, R/learn_graph.R (MIT license); notice below:
//
//   MIT License. YEAR: 2019. COPYRIGHT HOLDER: Cole Trapnell.
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this
//   software and associated documentation files (the "Software"), to deal in the Software
//   without restriction, including without limitation the rights to use, copy, modify,
//   merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
//   permit persons to whom the Software is furnished to do so, subject to the following
//   conditions: The above copyright notice and this permission notice shall be included
//   in all copies or substantial portions of the Software.
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
//   INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
//   PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
//   HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
//   CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE
//   OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// The matrix primitives use the products and solve of matrix_ops.h, the binary80 sums of
// curve/curve_reductions.h and the minimum spanning tree of cluster_tree/cluster_tree.h
// (catalog "lower").
// Use the reference FMA rounding for soft weights and the objective on every host.
#include "simpleppt.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <memory>
#include <utility>
#include <vector>

#include "../elementary/elementary.h"
#include "../curve/curve_reductions.h"
#include "../cluster_tree/cluster_tree.h"
#include "../common/host_memory.h"
#include "../common/parallel_ranges.h"
#include "soft_window.h"

namespace tnx_traj::ppt {
namespace {

using tnx_traj::curve::Ext80;
using tnx_traj::curve::ext80_add_m;
using tnx_traj::curve::ext80_to_double;
using tnx_traj::curve::ext80_zero;

// Error when every entry of the cost matrix is zero, so that the spanning tree has no
// edge.
constexpr const char* k_empty_graph_message =
    "SimplePPT: all squared distances between the principal points are zero, so their "
    "spanning tree has no edge";
// Error for K = 1 with a non-zero 1 x 1 cost (Monocle 3 stops on this input in the first
// center update).
constexpr const char* k_single_point_message =
    "SimplePPT needs at least two principal points, got one";

bool all_finite(const double* x, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(x[i])) return false;
    return true;
}

size_t idx(int64_t i, int64_t j, int64_t rows) {
    return static_cast<size_t>(i) + static_cast<size_t>(j) * static_cast<size_t>(rows);
}

// Explicit transpose of a column-major rows x cols matrix into cols x rows.
void transpose(const double* m, int64_t rows, int64_t cols, double* out) {
    for (int64_t j = 0; j < cols; ++j)
        for (int64_t i = 0; i < rows; ++i) out[idx(j, i, cols)] = m[idx(i, j, rows)];
}

}  // namespace

// Soft weights that are exactly zero. The exact value of exp(-746) is about 2^-1076.3,
// below half of the smallest positive binary64 value (2^-1075), so it rounds to +0, and
// so does exp(x) for every x below. The reference exp is checked once per process to return
// +0 at -746, -800, -1000, -1e6 and -inf (it is non-decreasing, so then also between
// them); otherwise no term is skipped. A skipped weight is the +0 that exp returns, and
// the binary80 row and column sums skip +0 terms with the same result (an accumulator
// that starts at +0 and adds terms >= 0 is never -0, and adding +0 to it leaves it
// unchanged).
namespace {
constexpr double kZeroExponent = -746.0;
bool exp_is_zero_below_threshold() {
    static const bool zero = [] {
        const double probes[] = {kZeroExponent, -800.0, -1000.0, -1.0e6, -HUGE_VAL};
        for (double probe : probes) {
            const double value = elem::exp_ref(probe, true);
            if (!(value == 0.0) || std::signbit(value)) return false;
        }
        return true;
    }();
    return zero;
}
}  // namespace

// Rows of a row tile of the m x K matrices: about kTileBytes of doubles, a size that keeps the passes over
// a tile in the processor caches (one tile of all rows is slower: 11 % for 100,000 cells and about 200
// principal points on 8 threads), and at least kMinTileRows. A tile takes fewer rows only when the host
// memory that is available does not hold it.
constexpr int64_t kTileBytes = int64_t{16} << 20;
constexpr int64_t kMinTileRows = 1024;
// Work per worker thread below which fewer workers are used.
constexpr int64_t kMinWorkPerThread = 32768;

// The soft assignment and the center update work on the m x K matrix P in row
// tiles [r0, r1) (one tile holding all rows when the products are formed in one
// call). Every element gets the operations of the one-call form, and every
// reduction (row sums in increasing column order, column sums in increasing row
// order, the K panels of X P) keeps its order, so the results do not depend
// on the tiles or on the number of threads.
Status simpleppt(const BlasLapack& blas, const double* X, int64_t d, int64_t m,
                 const double* C0, int64_t K, const PptParams& params,
                 PptResult* out, Diagnostics* diagnostics) {
    try {
        if (out == nullptr || X == nullptr || C0 == nullptr) return Status::invalid_argument;
        if (d < 1 || m < 1 || K < 1) return Status::invalid_argument;
        if (params.maxiter < 1) return Status::unsupported;
        const size_t dm = static_cast<size_t>(d) * static_cast<size_t>(m);
        const size_t dk = static_cast<size_t>(d) * static_cast<size_t>(K);
        const size_t kk = static_cast<size_t>(K) * static_cast<size_t>(K);
        const size_t mk = static_cast<size_t>(m) * static_cast<size_t>(K);
        if (!all_finite(X, dm) || !all_finite(C0, dk)) return Status::unsupported;
        if (!std::isfinite(params.gamma) || !std::isfinite(params.sigma) ||
            !std::isfinite(params.eps))
            return Status::unsupported;
        const double gamma = params.gamma;
        const double sigma = params.sigma;
        const int64_t threads = params.threads < 1 ? 1 : params.threads;

        // Quantities that do not change between iterations (the reference recomputes them
        // with identical results): X^T and the column sums of X^2.
        std::vector<double> x_t(dm);
        transpose(X, d, m, x_t.data());
        std::vector<double> norm_x(static_cast<size_t>(m));
        colmajor_col_sums_squared(X, d, m, norm_x.data());
        if (!all_finite(norm_x.data(), norm_x.size())) return Status::unsupported;

        // Products in pieces: X^T C (m x d times d x K) row tile by row tile and
        // X P (d x m times m x K) over the K panels of each tile. Both run the
        // level-3 driver for the same m K d; the tile boundaries are panel starts of
        // the inner dimension m of X P.
        const int64_t int_max = 2147483647;
        const bool parts = blas.dgemm_nn_part != nullptr && blas.dgemm_nn_takes_driver != nullptr &&
                           blas.dgemm_k_panel_floor != nullptr && m <= int_max && K <= int_max &&
                           d <= int_max && blas.dgemm_nn_takes_driver(m, K, d);
        std::vector<int64_t> tile_starts{0};
        if (parts) {
            // The rows of a cache tile, fewer when the host memory that is available now does not hold
            // them beside the vectors of the cells and the K x K matrices allocated below.
            const int64_t held = 48 * m + 32 * K * K;
            const int64_t room = host_memory::available_host_bytes();
            int64_t rows = std::max<int64_t>(kMinTileRows, kTileBytes / (8 * K));
            if (room >= 0 && std::max<int64_t>(0, room - held) / (8 * K) < rows)
                rows = std::max<int64_t>(kMinTileRows, std::max<int64_t>(0, room - held) / (8 * K));
            while (tile_starts.back() + rows < m) {
                const int64_t start = tile_starts.back();
                int64_t next = blas.dgemm_k_panel_floor(m, start + rows);
                for (int64_t l = start + rows; next <= start && l < m; ++l)
                    next = blas.dgemm_k_panel_floor(m, l + 1);
                if (next <= start || next >= m) break;
                tile_starts.push_back(next);
            }
        }
        tile_starts.push_back(m);
        int64_t max_tile = 0;
        for (size_t t = 0; t + 1 < tile_starts.size(); ++t)
            max_tile = std::max(max_tile, tile_starts[t + 1] - tile_starts[t]);
        // Without the pieces the products need the whole matrix.
        const bool whole = params.keep_assignment || !parts;
        // C^T C (K x d times d x K) by row ranges when it runs the level-3 driver.
        const bool square_parts = blas.dgemm_nn_part != nullptr && blas.dgemm_nn_takes_driver != nullptr &&
                                  K <= int_max && d <= int_max && blas.dgemm_nn_takes_driver(K, K, d);

        std::vector<double> C(C0, C0 + dk);          // current principal points, d x K
        std::vector<double> c_t(dk);                 // C^T, K x d
        std::vector<double> norm_c(static_cast<size_t>(K));
        // One K x K work buffer holds, in turn, Phi (column-major), its row-major view for
        // the tree, the symmetric tree weight matrix stree, and Q.
        std::vector<double> work(kk);
        std::vector<double> indicator(kk);           // W = stree != 0
        // dist_XC -> Phi_XC -> P: the whole m x K matrix, or one row tile.
        std::vector<double> P(whole ? mk : static_cast<size_t>(max_tile) * static_cast<size_t>(K));
        std::vector<double> min_dist(static_cast<size_t>(m));
        std::vector<double> row_total(static_cast<size_t>(m));
        std::vector<Ext80> row_acc(static_cast<size_t>(m));
        std::vector<double> log_terms(static_cast<size_t>(m));
        std::vector<Ext80> col_acc(static_cast<size_t>(K));
        std::vector<double> nonzero;                 // stree entries, column-major
        std::vector<double> inverse(kk), XP(dk), B(dk);
        std::vector<double> degree(static_cast<size_t>(K)), col_p(static_cast<size_t>(K));
        std::vector<double> objectives;
        // The soft assignment over the principal points that can get a non-zero weight
        // (soft_window.h), where it applies; the same results as the passes below.
        std::unique_ptr<window::SoftAssignment> soft_window;
        if (parts) {
            window::Inputs in;
            in.blas = &blas;
            in.X = X;
            in.x_t = x_t.data();
            in.norm_x = norm_x.data();
            in.d = d;
            in.m = m;
            in.K = K;
            in.sigma = sigma;
            in.threads = threads;
            in.tile_starts = &tile_starts;
            if (window::SoftAssignment::applies(in, exp_is_zero_below_threshold()))
                soft_window = std::make_unique<window::SoftAssignment>(in);
        }

        for (int64_t iter = 1; iter <= params.maxiter; ++iter) {
            // ---- cost matrix Phi = norm_sq + norm_sq^T - 2 * C^T C
            colmajor_col_sums_squared(C.data(), d, K, norm_c.data());
            if (!all_finite(norm_c.data(), norm_c.size())) return Status::unsupported;
            transpose(C.data(), d, K, c_t.data());
            Status st = Status::ok;
            const int64_t min_columns_kk = std::max<int64_t>(1, kMinWorkPerThread / K);
            if (square_parts) {
                // C^T C by row ranges (the same elements as the one-call product).
                if (!all_finite(c_t.data(), dk) || !all_finite(C.data(), dk)) return Status::unsupported;
                parallel_ranges(K, threads, min_columns_kk, [&](int64_t r0, int64_t r1) {
                    blas.dgemm_nn_part(K, K, d, 1.0, c_t.data() + r0, K, C.data(), d, work.data() + r0, K,
                                       r0, r1, 0, K, 0, d);
                });
            } else {
                st = matrix_product(blas, c_t.data(), K, d, C.data(), K, work.data());
                if (st != Status::ok) return st;
            }
            std::vector<char> column_ok(static_cast<size_t>(K), 1);
            parallel_ranges(K, threads, min_columns_kk, [&](int64_t j0, int64_t j1) {
                for (int64_t j = j0; j < j1; ++j) {
                    bool finite = true;
                    for (int64_t i = 0; i < K; ++i) {
                        const size_t p = idx(i, j, K);
                        const double twice = 2.0 * work[p];
                        work[p] = (norm_c[static_cast<size_t>(j)] + norm_c[static_cast<size_t>(i)]) - twice;
                        if (!std::isfinite(work[p])) finite = false;
                    }
                    column_ok[static_cast<size_t>(j)] = finite;
                }
            });
            for (char ok : column_ok)
                if (!ok) return Status::unsupported;

            // ---- minimum spanning tree of the weighted graph of the lower triangle of Phi
            // (diagonal included). tnx_traj::mst reads row-major matrices: transpose in
            // place (a no-op when Phi is exactly symmetric), by square blocks.
            {
                constexpr int64_t kBlock = 64;
                const int64_t blocks = (K + kBlock - 1) / kBlock;
                std::vector<std::pair<int64_t, int64_t>> pairs;   // (bj, bi), bi >= bj
                for (int64_t bj = 0; bj < blocks; ++bj)
                    for (int64_t bi = bj; bi < blocks; ++bi) pairs.emplace_back(bj, bi);
                parallel_ranges(static_cast<int64_t>(pairs.size()), threads, 8, [&](int64_t q0, int64_t q1) {
                    for (int64_t q = q0; q < q1; ++q) {
                        const int64_t bj = pairs[static_cast<size_t>(q)].first, bi = pairs[static_cast<size_t>(q)].second;
                        for (int64_t j = bj * kBlock; j < std::min(K, (bj + 1) * kBlock); ++j)
                            for (int64_t i = std::max(j + 1, bi * kBlock); i < std::min(K, (bi + 1) * kBlock); ++i) {
                                const size_t a = idx(i, j, K), b = idx(j, i, K);
                                const double t = work[a];
                                work[a] = work[b];
                                work[b] = t;
                            }
                    }
                });
            }
            tnx_traj::mst::Tree tree;
            st = tnx_traj::mst::minimum_spanning_tree(work.data(), K, tnx_traj::mst::Catalog::lower,
                                                    &tree);
            if (st == Status::reference_error) {
                if (diagnostics) diagnostics->message = k_empty_graph_message;
                return st;
            }
            if (st != Status::ok) return st;
            tnx_traj::mst::tree_weight_matrix(tree, K, work.data());   // stree, symmetric

            // W = (stree != 0); obj_W = the sum of all entries of stree in column-major order. Zero terms
            // leave a binary80 accumulator that started at +0 unchanged, so only the
            // non-zero entries are added (same accumulator, same result).
            nonzero.clear();
            {
                // Column ranges, their non-zero entries joined in column-major order.
                const int64_t ranges = std::max<int64_t>(1, std::min<int64_t>(threads, K / min_columns_kk));
                std::vector<std::vector<double>> found(static_cast<size_t>(ranges));
                parallel_ranges(ranges, threads, 1, [&](int64_t range_begin, int64_t range_end) {
                    for (int64_t range = range_begin; range < range_end; ++range) {
                        const size_t p0 = static_cast<size_t>(K * range / ranges) * static_cast<size_t>(K);
                        const size_t p1 = static_cast<size_t>(K * (range + 1) / ranges) * static_cast<size_t>(K);
                        std::vector<double>& list = found[static_cast<size_t>(range)];
                        for (size_t p = p0; p < p1; ++p) {
                            const bool edge = work[p] != 0.0;
                            indicator[p] = edge ? 1.0 : 0.0;
                            if (edge) list.push_back(work[p]);
                        }
                    }
                });
                for (const auto& list : found) nonzero.insert(nonzero.end(), list.begin(), list.end());
            }
            const double obj_w = extended_sum_all(nonzero.data(), static_cast<int64_t>(nonzero.size()));

            // ---- soft assignment, with the column sums of P and X P of generate_centers
            // dist_XC = norm_X_sq + norm_C_sq - 2 * X^T C
            if (!parts) {
                st = matrix_product(blas, x_t.data(), m, d, C.data(), K, P.data());
                if (st != Status::ok) return st;
            }
            for (auto& acc : col_acc) acc = ext80_zero();
            bool p_finite = true;
            const bool skip_zero = exp_is_zero_below_threshold();
            using Windowed = window::SoftAssignment::Result;
            Windowed windowed = Windowed::not_applied;
            if (soft_window)
                windowed = soft_window->run(C.data(), norm_c.data(), whole ? P.data() : nullptr, min_dist.data(),
                                            row_total.data(), log_terms.data(), col_acc.data(), XP.data(),
                                            &p_finite);
            if (windowed == Windowed::non_finite_distance) return Status::unsupported;
            for (size_t t = 0; windowed == Windowed::not_applied && t + 1 < tile_starts.size(); ++t) {
                const int64_t r0 = tile_starts[t], r1 = tile_starts[t + 1], rows = r1 - r0;
                double* Pt = whole ? P.data() + r0 : P.data();
                const int64_t ld = whole ? m : rows;
                const int64_t row_ranges = std::max<int64_t>(
                    1, std::min<int64_t>({threads, rows, rows * K / kMinWorkPerThread}));
                std::vector<char> dist_ok(static_cast<size_t>(row_ranges), 1), p_ok(static_cast<size_t>(row_ranges), 1);
                parallel_ranges(row_ranges, threads, 1, [&](int64_t range_begin, int64_t range_end) {
                    for (int64_t range = range_begin; range < range_end; ++range) {
                        const int64_t a = rows * range / row_ranges, b = rows * (range + 1) / row_ranges;
                        if (a == b) continue;
                        if (parts)
                            blas.dgemm_nn_part(m, K, d, 1.0, x_t.data() + (r0 + a), m, C.data(), d, Pt + a,
                                               ld, r0 + a, r0 + b, 0, K, 0, d);
                        // dist_XC and min_dist = apply(dist_XC, 1, min) (first column, then the
                        // later columns in increasing order).
                        bool finite = true;
                        for (int64_t k = 0; k < K; ++k)
                            for (int64_t n = a; n < b; ++n) {
                                double& v = Pt[n + k * ld];
                                const double twice = 2.0 * v;
                                v = (norm_x[static_cast<size_t>(r0 + n)] + norm_c[static_cast<size_t>(k)]) - twice;
                                if (!std::isfinite(v)) finite = false;
                                double& lowest = min_dist[static_cast<size_t>(r0 + n)];
                                if (k == 0 || v < lowest) lowest = v;
                            }
                        dist_ok[static_cast<size_t>(range)] = finite;
                        // Phi_XC = exp(-(dist_XC - min_dist) / sigma); row sums in increasing column order.
                        // A weight whose exponent is below kZeroExponent is the +0 that exp
                        // returns and leaves the row sum unchanged.
                        for (int64_t n = a; n < b; ++n) row_acc[static_cast<size_t>(r0 + n)] = ext80_zero();
                        for (int64_t k = 0; k < K; ++k)
                            for (int64_t n = a; n < b; ++n) {
                                double& v = Pt[n + k * ld];
                                const double shifted = v - min_dist[static_cast<size_t>(r0 + n)];
                                const double scaled = (-shifted) / sigma;
                                if (skip_zero && scaled < kZeroExponent) {
                                    v = 0.0;
                                    continue;
                                }
                                const double phi = elem::exp_ref(scaled, true);
                                v = phi;
                                row_acc[static_cast<size_t>(r0 + n)] = ext80_add_m(row_acc[static_cast<size_t>(r0 + n)], phi);
                            }
                        for (int64_t n = a; n < b; ++n)
                            row_total[static_cast<size_t>(r0 + n)] = ext80_to_double(row_acc[static_cast<size_t>(r0 + n)]);
                        // P = Phi_XC / row sums: a zero weight over a positive total stays the same zero.
                        bool p_fin = true;
                        for (int64_t k = 0; k < K; ++k)
                            for (int64_t n = a; n < b; ++n) {
                                double& v = Pt[n + k * ld];
                                const double total = row_total[static_cast<size_t>(r0 + n)];
                                if (!(v == 0.0 && total > 0.0)) v = v / total;
                                if (!std::isfinite(v)) p_fin = false;
                            }
                        p_ok[static_cast<size_t>(range)] = p_fin;
                        // obj = -sigma * sum(log(row sums of Phi_XC) - min_dist / sigma)
                        for (int64_t n = a; n < b; ++n) {
                            const double l = elem::log_ref(row_total[static_cast<size_t>(r0 + n)], true);
                            const double s = min_dist[static_cast<size_t>(r0 + n)] / sigma;
                            log_terms[static_cast<size_t>(r0 + n)] = l - s;
                        }
                    }
                });
                for (int64_t range = 0; range < row_ranges; ++range) {
                    if (!dist_ok[static_cast<size_t>(range)]) return Status::unsupported;
                    if (!p_ok[static_cast<size_t>(range)]) p_finite = false;
                }
                // Column sums of P in increasing row order, carried from tile to tile, and the
                // panels of X P that lie in this tile, by column ranges (a non-finite P
                // is rejected below, as matrix_product rejects it).
                const int64_t min_columns = std::max<int64_t>(1, kMinWorkPerThread / rows);
                const bool add_products = parts && p_finite;
                parallel_ranges(K, threads, min_columns, [&](int64_t j0, int64_t j1) {
                    for (int64_t j = j0; j < j1; ++j) {
                        Ext80 acc = col_acc[static_cast<size_t>(j)];
                        const double* column = Pt + j * ld;
                        for (int64_t n = 0; n < rows; ++n)
                            if (column[n] != 0.0) acc = ext80_add_m(acc, column[n]);   // zeros add nothing
                        col_acc[static_cast<size_t>(j)] = acc;
                    }
                    if (add_products)
                        blas.dgemm_nn_part(d, K, m, 1.0, X + r0 * d, d, Pt + j0 * ld, ld, XP.data() + j0 * d, d,
                                           0, d, j0, j1, r0, r1);
                });
            }
            const double total = extended_sum_all(log_terms.data(), m);
            const double obj_p = (-sigma) * total;

            const double obj = obj_w + (gamma * obj_p);
            objectives.push_back(obj);
            if (iter > 1) {
                const double previous = objectives[static_cast<size_t>(iter - 2)];
                const double relative_diff = std::fabs(previous - obj) / std::fabs(previous);
                if (relative_diff < params.eps) break;
            }

            // ---- generate_centers:
            // Q = 2 * (diag(column sums of W) - W) + gamma * diag(column sums of P)
            // K = 1 (the cost was non-zero, else the tree step stopped): an error in the
            // first iteration, as in Monocle 3.
            if (K == 1) {
                if (diagnostics) diagnostics->message = k_single_point_message;
                return Status::reference_error;
            }
            parallel_ranges(K, threads, min_columns_kk, [&](int64_t j0, int64_t j1) {
                for (int64_t j = j0; j < j1; ++j) {
                    int64_t count = 0;
                    for (int64_t i = 0; i < K; ++i)
                        if (indicator[idx(i, j, K)] != 0.0) ++count;
                    degree[static_cast<size_t>(j)] = static_cast<double>(count);
                    col_p[static_cast<size_t>(j)] = ext80_to_double(col_acc[static_cast<size_t>(j)]);
                }
            });
            parallel_ranges(K, threads, min_columns_kk, [&](int64_t j0, int64_t j1) {
                for (int64_t j = j0; j < j1; ++j)
                    for (int64_t i = 0; i < K; ++i) {
                        const size_t p = idx(i, j, K);
                        const double dg = (i == j) ? degree[static_cast<size_t>(i)] : 0.0;
                        const double dp = (i == j) ? col_p[static_cast<size_t>(i)] : 0.0;
                        const double left = 2.0 * (dg - indicator[p]);
                        const double right = gamma * dp;
                        work[p] = left + right;   // Q
                    }
            });
            // B = gamma * (X P); C = B Q^-1
            if (parts) {
                if (!p_finite) return Status::unsupported;
            } else {
                st = matrix_product(blas, X, d, m, P.data(), K, XP.data());
                if (st != Status::ok) return st;
            }
            for (size_t p = 0; p < dk; ++p) B[p] = gamma * XP[p];
            st = matrix_inverse(blas, work.data(), K, inverse.data(), diagnostics, threads);
            if (st != Status::ok) return st;
            st = matrix_product(blas, B.data(), d, K, inverse.data(), K, C.data());
            if (st != Status::ok) return st;
        }

        out->centers = C;
        out->tree_weights = indicator;
        if (params.keep_assignment)
            out->assignment = std::move(P);
        else
            out->assignment.clear();
        out->objectives = objectives;
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::internal_error;
    } catch (...) {
        return Status::internal_error;
    }
}

}  // namespace tnx_traj::ppt
