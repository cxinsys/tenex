// Hartigan-Wong k-means, its start from k random rows and Monocle 3's
// seed-rows / jitter / retry sequence.
//
// The k-means algorithm follows J. A. Hartigan and M. A. Wong, "Algorithm AS 136: A
// K-Means Clustering Algorithm", Applied Statistics 28(1), 100-108 (1979).
//
// The Monocle sequence (monocle_kmeans) is adapted from Monocle 3 1.4.27, R/learn_graph.R,
// multi_component_RGE (MIT license); notice below:
//   Copyright (c) 2019 Cole Trapnell
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this
//   software and associated documentation files (the "Software"), to deal in the
//   Software without restriction, including without limitation the rights to use, copy,
//   modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
//   and to permit persons to whom the Software is furnished to do so, subject to the
//   following conditions: The above copyright notice and this permission notice shall be
//   included in all copies or substantial portions of the Software.
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
//   INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
//   PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
//   HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
//   CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE
//   OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// Build with -ffp-contract=off and without fast-math.

#include "hartigan_wong_kmeans.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <cmath>
#include <limits>
#include <string>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include "../common/parallel_ranges.h"
#include "kmeans_scan.h"
#include "../../test_hooks.h"

namespace tnx_traj::kmeans {
namespace {

constexpr int32_t kIfaultSuccess = 0;
constexpr int32_t kIfaultNotConverged = 2;
constexpr int32_t kIfaultStepLimit = 4;

}  // namespace

namespace scan {
namespace {
ScanFn select_scan() {
    bool avx2 = false;
#if (defined(__x86_64__) || defined(__i386__)) && !defined(TNX_DISABLE_X86_SIMD) && !defined(_MSC_VER)
    __builtin_cpu_init();
    avx2 = __builtin_cpu_supports("avx2");
#endif
    if (const char* env = tenex_hooks::get("kmeans_isa")) {
        if (std::strcmp(env, "scalar") == 0) return nullptr;
        if (std::strcmp(env, "avx2") != 0) throw std::invalid_argument("the hook kmeans_isa must be scalar or avx2");
        if (!avx2)
            throw std::runtime_error("the hook kmeans_isa requests an instruction set this CPU or build does not "
                                     "support, and no other one is used instead");
    }
#if (defined(__x86_64__) || defined(__i386__)) && !defined(TNX_DISABLE_X86_SIMD) && !defined(_MSC_VER)
    if (avx2) return &scan_clusters_avx2;
#endif
    return nullptr;
}
}  // namespace

ScanFn selected() {
    static const ScanFn chosen = select_scan();
    return chosen;
}
}  // namespace scan

namespace {

// Index of the lowest set bit of a non-zero word.
inline int lowest_bit(uint64_t bits) {
#if defined(_MSC_VER)
    unsigned long index = 0;
    _BitScanForward64(&index, bits);
    return static_cast<int>(index);
#else
    return __builtin_ctzll(bits);
#endif
}

double squared_distance(const double* p, const double* q, int64_t d) {
    double s = 0.0;
    for (int64_t j = 0; j < d; ++j) {
        const double t = p[j] - q[j];
        s = s + t * t;
    }
    return s;
}

// The centers on a uniform grid of the bounding box of the points (two dimensions), for the
// optimal-transfer scan over the centers that it does not rule out (InitialAssignment::grid_scan).
// Each center is kept in the cell of its current position (the cell rule of `cell` below, which
// is monotone in the coordinate, so a center within [x - r, x + r] lies in a cell between
// cell(x - r) and cell(x + r)).
class CenterGrid {
public:
    void build(const double* x, int64_t m, const double* c, int64_t k) {
        double lo[2] = {x[0], x[1]}, hi[2] = {x[0], x[1]};
        for (int64_t i = 0; i < m; ++i)
            for (int a = 0; a < 2; ++a) {
                lo[a] = std::min(lo[a], x[2 * i + a]);
                hi[a] = std::max(hi[a], x[2 * i + a]);
            }
        for (int64_t l = 0; l < k; ++l)   // the centers are means of points, so inside the box; kept general
            for (int a = 0; a < 2; ++a) {
                lo[a] = std::min(lo[a], c[2 * l + a]);
                hi[a] = std::max(hi[a], c[2 * l + a]);
            }
        lo_[0] = lo[0];
        lo_[1] = lo[1];
        const double w = hi[0] - lo[0], h = hi[1] - lo[1], extent = std::max(w, h);
        double side = extent > 0.0 ? extent : 1.0;
        const int coarse = static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(4, static_cast<int64_t>(std::sqrt(static_cast<double>(k)) / 4))));
        const double ch = extent / coarse;
        // (a box too small for the cells of the histogram to be numbers: one side for the whole box)
        if (extent > 0.0 && k > 1 && ch > 0.0 && std::isfinite(w / ch) && std::isfinite(h / ch)) {
            // about two centers per cell at the median, over the centers, of their density on a
            // coarse histogram; at most 4 k + 64 cells
            const int n0 = std::max(1, static_cast<int>(std::ceil(w / ch))), n1 = std::max(1, static_cast<int>(std::ceil(h / ch)));
            std::vector<int64_t> counts(static_cast<size_t>(n0) * n1, 0), own(static_cast<size_t>(k));
            for (int64_t l = 0; l < k; ++l) {
                own[l] = static_cast<int64_t>(clamp_cell(c[2 * l + 1], lo[1], 1.0 / ch, n1)) * n0 +
                         clamp_cell(c[2 * l], lo[0], 1.0 / ch, n0);
                ++counts[own[l]];
            }
            for (int64_t l = 0; l < k; ++l) own[l] = counts[own[l]];
            std::nth_element(own.begin(), own.begin() + k / 2, own.end());
            side = std::sqrt(2.0 * ch * ch / static_cast<double>(own[k / 2]));
            const double cells = (std::floor(w / side) + 1.0) * (std::floor(h / side) + 1.0);
            const double limit = 4.0 * static_cast<double>(k) + 64.0;
            if (cells > limit) side *= std::sqrt(cells / limit);
            if (!(side > 0.0) || !std::isfinite(side)) side = extent;
        }
        inv_side_ = 1.0 / side;
        n_[0] = std::max(1, static_cast<int>(std::min(65535.0, std::floor(w / side) + 1.0)));
        n_[1] = std::max(1, static_cast<int>(std::min(65535.0, std::floor(h / side) + 1.0)));
        // a rounding margin of the coordinates of the query square
        margin_ = 0x1p-40 * (std::fabs(lo[0]) + std::fabs(lo[1]) + std::fabs(hi[0]) + std::fabs(hi[1]) + 2.0 * extent);
        cells_.assign(static_cast<size_t>(n_[0]) * n_[1], {});
        cell_of_.assign(static_cast<size_t>(k), 0);
        slot_of_.assign(static_cast<size_t>(k), 0);
        for (int64_t l = 0; l < k; ++l) insert(l, c + 2 * l);
    }

    // The center l now at c (after a transfer).
    void move(int64_t l, const double* c) {
        const int32_t to = cell(c);
        if (to == cell_of_[l]) return;
        std::vector<int32_t>& from = cells_[cell_of_[l]];
        const int32_t last = from.back();
        from[slot_of_[l]] = last;
        slot_of_[last] = slot_of_[l];
        from.pop_back();
        insert(l, c, to);
    }

    // f(l) for every center in the cells that meet the square of half side r around (x0, x1).
    template <class F>
    void within(double x0, double x1, double r, F&& f) const {
        r = r * (1.0 + 0x1p-40) + margin_;
        const int a0 = clamp_cell(x0 - r, lo_[0], inv_side_, n_[0]), a1 = clamp_cell(x0 + r, lo_[0], inv_side_, n_[0]);
        const int b0 = clamp_cell(x1 - r, lo_[1], inv_side_, n_[1]), b1 = clamp_cell(x1 + r, lo_[1], inv_side_, n_[1]);
        for (int b = b0; b <= b1; ++b)
            for (int a = a0; a <= a1; ++a)
                for (const int32_t l : cells_[static_cast<size_t>(b) * n_[0] + a]) f(l);
    }

private:
    static int clamp_cell(double v, double lo, double inv, int n) {
        const double t = std::floor((v - lo) * inv);
        if (!(t >= 0.0)) return 0;
        if (t >= static_cast<double>(n - 1)) return n - 1;
        return static_cast<int>(t);
    }
    int32_t cell(const double* c) const {
        return clamp_cell(c[1], lo_[1], inv_side_, n_[1]) * n_[0] + clamp_cell(c[0], lo_[0], inv_side_, n_[0]);
    }
    void insert(int64_t l, const double* c, int32_t at = -1) {
        if (at < 0) at = cell(c);
        cell_of_[l] = at;
        slot_of_[l] = static_cast<int32_t>(cells_[at].size());
        cells_[at].push_back(static_cast<int32_t>(l));
    }

    double lo_[2] = {0.0, 0.0}, inv_side_ = 1.0, margin_ = 0.0;
    int n_[2] = {1, 1};
    std::vector<std::vector<int32_t>> cells_;
    std::vector<int32_t> cell_of_, slot_of_;
};

class HartiganWong {
public:
    HartiganWong(const double* x_colmajor, int64_t m, int64_t d, const double* c_colmajor,
                 int64_t k, int64_t threads = 1, const InitialAssignment* assignment = nullptr)
        : m_(m), d_(d), k_(k), threads_(threads < 1 ? 1 : threads),
          assignment_(assignment != nullptr && assignment->assign != nullptr && d == 2 ? assignment : nullptr),
          grid_scan_(assignment != nullptr && assignment->grid_scan && d == 2),
          x_(static_cast<size_t>(m * d)), c_(static_cast<size_t>(k * d)), ct_(static_cast<size_t>(k * d)),
          own_(static_cast<size_t>(m)), second_(static_cast<size_t>(m)),
          count_(static_cast<size_t>(k)), add_(static_cast<size_t>(k)),
          remove_(static_cast<size_t>(k)) {
        for (int64_t i = 0; i < m; ++i)
            for (int64_t j = 0; j < d; ++j) x_[i * d + j] = x_colmajor[i + m * j];
        for (int64_t l = 0; l < k; ++l)
            for (int64_t j = 0; j < d; ++j) c_[l * d + j] = c_colmajor[l + k * j];
    }

    // Returns false (empty cluster) or true; fills iter/ifault on success.
    bool run(int32_t iter_max, int32_t* iter_out, int32_t* ifault_out) {
        initial_assignment();
        if (!recompute_centers()) return false;
        for (int64_t l = 0; l < k_; ++l) refresh_factors(l);
        if (grid_scan_) grid_.build(x_.data(), m_, c_.data(), k_);
        std::vector<std::pair<int32_t, double>> near;   // grid scan: the centers that can win, with their distances

        std::vector<int64_t> last_optimal_transfer_step(static_cast<size_t>(k_), 0);
        std::vector<int64_t> previous_optimal_transfer_step(static_cast<size_t>(k_), 0);
        std::vector<int64_t> last_quick_transfer_step(static_cast<size_t>(k_), 0);
        std::vector<char> quick_transfer_moved(static_cast<size_t>(k_), 0);
        int64_t steps_without_transfer = 0;  // convergence counter

        // live(l) of an optimal-transfer step (from the second pass on): a quick
        // transfer in the last stage, an optimal transfer earlier in this pass, or one
        // after this point in the previous pass. The set changes only when a step
        // reaches a cluster's previous-pass transfer step (it may leave) and after a
        // transfer (both clusters join for the rest of the pass), so it is kept as a
        // bit set, and a point whose own cluster is not live scans the live clusters
        // only, in increasing order: the clusters it compares and the comparisons are
        // those of a scan over all clusters that skips the others.
        const size_t words = static_cast<size_t>((k_ + 63) / 64);
        std::vector<uint64_t> live_bits(words, 0);
        std::vector<int64_t> leave_start(static_cast<size_t>(m_) + 2, 0), leave_list(static_cast<size_t>(k_));
        auto set_live = [&](int64_t l) { live_bits[static_cast<size_t>(l) >> 6] |= uint64_t{1} << (l & 63); };
        auto is_live = [&](int64_t l) { return (live_bits[static_cast<size_t>(l) >> 6] >> (l & 63)) & 1u; };

        for (int32_t iter = 1; iter <= iter_max; ++iter) {
            // ---------------- optimal-transfer pass
            if (iter > 1) {
                previous_optimal_transfer_step.swap(last_optimal_transfer_step);
                std::fill(last_optimal_transfer_step.begin(), last_optimal_transfer_step.end(), 0);
                // The live set of step 1 and, by step, the clusters whose previous-pass
                // step is reached there.
                std::fill(live_bits.begin(), live_bits.end(), 0);
                std::fill(leave_start.begin(), leave_start.end(), 0);
                for (int64_t l = 0; l < k_; ++l) {
                    const int64_t p = previous_optimal_transfer_step[l];
                    if (quick_transfer_moved[l] || p > 1) set_live(l);
                    if (p >= 2 && p <= m_) ++leave_start[static_cast<size_t>(p) + 1];
                }
                for (int64_t v = 1; v <= m_ + 1; ++v) leave_start[static_cast<size_t>(v)] += leave_start[static_cast<size_t>(v) - 1];
                std::vector<int64_t> fill(leave_start.begin(), leave_start.end() - 1);
                for (int64_t l = 0; l < k_; ++l) {
                    const int64_t p = previous_optimal_transfer_step[l];
                    if (p >= 2 && p <= m_) leave_list[static_cast<size_t>(fill[static_cast<size_t>(p)]++)] = l;
                }
            }
            for (int64_t i = 0; i < m_; ++i) {
                const int64_t step = i + 1;
                ++steps_without_transfer;
                if (iter > 1)
                    for (int64_t e = leave_start[static_cast<size_t>(step)]; e < leave_start[static_cast<size_t>(step) + 1]; ++e) {
                        const int64_t l = leave_list[static_cast<size_t>(e)];
                        const int64_t last = last_optimal_transfer_step[l];
                        if (!quick_transfer_moved[l] && !(last != 0 && last < step))
                            live_bits[static_cast<size_t>(l) >> 6] &= ~(uint64_t{1} << (l & 63));
                    }
                const int64_t a = own_[i];
                if (count_[a] != 1) {
                    const double* xi = &x_[i * d_];
                    const double removal = squared_distance(xi, &c_[a * d_], d_) * remove_[a];
                    const int64_t b = second_[i];
                    int64_t candidate = b;
                    double cost = squared_distance(xi, &c_[b * d_], d_) * add_[b];
                    auto consider = [&](int64_t l) {
                        const double threshold = cost / add_[l];
                        const double dl = squared_distance(xi, &c_[l * d_], d_);
                        if (dl < threshold) {
                            candidate = l;
                            cost = dl * add_[l];
                        }
                    };
                    const bool all_clusters = iter == 1 || is_live(a);
                    if (grid_scan_) {
                        // Only a center l with dl < cost / add[l] replaces the candidate, and the
                        // cost only falls during the scan, so dl < cost_b / add[l] <= 2 cost_b (a
                        // non-empty cluster has add >= 1/2; computed dl and threshold stay below
                        // 2 cost_b (1 + 2^-40)). The others leave the scan unchanged: the centers
                        // closer than that, in increasing order, give the result of the full scan.
                        const double reach = 2.0 * cost * (1.0 + 0x1p-40);
                        near.clear();
                        if (reach > 0.0)
                            grid_.within(xi[0], xi[1], std::sqrt(reach), [&](int32_t l) {
                                if (l == a || l == b) return;
                                if (!all_clusters && !is_live(l)) return;
                                const double dl = squared_distance(xi, &c_[l * d_], d_);
                                if (dl < reach) near.emplace_back(l, dl);
                            });
                        std::sort(near.begin(), near.end());
                        for (const auto& [l, dl] : near) {
                            const double threshold = cost / add_[l];
                            if (dl < threshold) {
                                candidate = l;
                                cost = dl * add_[l];
                            }
                        }
                    } else if (all_clusters) {
                        if (scan_ != nullptr) {
                            scan_(xi, d_, ct_.data(), add_.data(), k_, a, b, &candidate, &cost);
                        } else {
                            for (int64_t l = 0; l < k_; ++l)
                                if (l != a && l != b) consider(l);
                        }
                    } else {
                        for (size_t w = 0; w < words; ++w)
                            for (uint64_t bits = live_bits[w]; bits != 0; bits &= bits - 1) {
                                const int64_t l = static_cast<int64_t>(w * 64) + lowest_bit(bits);
                                if (l != a && l != b) consider(l);
                            }
                    }
                    if (cost >= removal) {
                        second_[i] = candidate;
                    } else {
                        transfer(i, a, candidate);
                        own_[i] = candidate;
                        second_[i] = a;
                        last_optimal_transfer_step[a] = step;
                        last_optimal_transfer_step[candidate] = step;
                        set_live(a);
                        set_live(candidate);
                        steps_without_transfer = 0;
                    }
                }
                if (steps_without_transfer == m_) {
                    *iter_out = iter;
                    *ifault_out = kIfaultSuccess;
                    return true;
                }
            }
            // ---------------- quick-transfer stage
            std::fill(last_quick_transfer_step.begin(), last_quick_transfer_step.end(), 0);
            const int64_t step_limit = 50 * m_;
            int64_t since_transfer = 0;
            for (int64_t s = 1;; ++s) {
                if (s >= step_limit) {
                    *iter_out = iter;
                    *ifault_out = kIfaultStepLimit;
                    return true;
                }
                const int64_t i = (s - 1) % m_;
                const int64_t a = own_[i];
                bool moved = false;
                if (count_[a] != 1) {
                    const int64_t b = second_[i];
                    auto recent = [&](int64_t l) {
                        if (last_quick_transfer_step[l] != 0 && s < last_quick_transfer_step[l] + m_) return true;
                        return s < last_optimal_transfer_step[l];
                    };
                    if (recent(a) || recent(b)) {
                        const double* xi = &x_[i * d_];
                        const double removal = squared_distance(xi, &c_[a * d_], d_) * remove_[a];
                        const double threshold = removal / add_[b];
                        const double db = squared_distance(xi, &c_[b * d_], d_);
                        if (db < threshold) {
                            transfer(i, a, b);
                            own_[i] = b;
                            second_[i] = a;
                            last_quick_transfer_step[a] = s;
                            last_quick_transfer_step[b] = s;
                            steps_without_transfer = 0;
                            moved = true;
                        }
                    }
                }
                since_transfer = moved ? 0 : since_transfer + 1;
                if (since_transfer == m_) break;
            }
            for (int64_t l = 0; l < k_; ++l) quick_transfer_moved[l] = (last_quick_transfer_step[l] != 0) ? 1 : 0;
            if (k_ == 2) {
                *iter_out = iter;
                *ifault_out = kIfaultSuccess;
                return true;
            }
        }
        *iter_out = iter_max + 1;
        *ifault_out = kIfaultNotConverged;
        return true;
    }

    void finish(Result* out) {
        recompute_centers();
        out->cluster.assign(static_cast<size_t>(m_), 0);
        for (int64_t i = 0; i < m_; ++i) out->cluster[i] = static_cast<int32_t>(own_[i] + 1);
        out->centers.assign(static_cast<size_t>(k_ * d_), 0.0);
        for (int64_t l = 0; l < k_; ++l)
            for (int64_t j = 0; j < d_; ++j) out->centers[l + k_ * j] = c_[l * d_ + j];
        out->size.assign(static_cast<size_t>(k_), 0);
        for (int64_t l = 0; l < k_; ++l) out->size[l] = static_cast<int32_t>(count_[l]);
        // Within-cluster sums of squares: dimension by dimension, points in index order.
        out->within_cluster_ss.assign(static_cast<size_t>(k_), 0.0);
        for (int64_t j = 0; j < d_; ++j) {
            for (int64_t i = 0; i < m_; ++i) {
                const int64_t l = own_[i];
                const double t = x_[i * d_ + j] - c_[l * d_ + j];
                out->within_cluster_ss[l] = out->within_cluster_ss[l] + t * t;
            }
        }
    }

private:
    // Every point's nearest and second-nearest centers: independent points, split over
    // the worker threads.
    void initial_assignment() {
        if (assignment_ != nullptr) {
            assignment_->assign(assignment_->context, x_.data(), m_, c_.data(), k_, own_.data(), second_.data());
            return;
        }
        parallel_ranges(m_, threads_, std::max<int64_t>(1, 32768 / std::max<int64_t>(k_, 1)),
                        [&](int64_t begin, int64_t end) { initial_assignment(begin, end); });
    }
    void initial_assignment(int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const double* xi = &x_[i * d_];
            int64_t near = 0, next = 1;
            double dn = squared_distance(xi, &c_[0], d_);
            double dx = squared_distance(xi, &c_[d_], d_);
            if (dx < dn) {
                std::swap(dn, dx);
                std::swap(near, next);
            }
            for (int64_t l = 2; l < k_; ++l) {
                const double dl = squared_distance(xi, &c_[l * d_], d_);
                if (dl < dx) {
                    if (dl < dn) {
                        dx = dn;
                        next = near;
                        dn = dl;
                        near = l;
                    } else {
                        dx = dl;
                        next = l;
                    }
                }
            }
            own_[i] = near;
            second_[i] = next;
        }
    }

    // Means of the current assignment; false when a cluster is empty.
    bool recompute_centers() {
        std::fill(count_.begin(), count_.end(), 0);
        std::vector<double> sum(static_cast<size_t>(k_ * d_), 0.0);
        for (int64_t i = 0; i < m_; ++i) {
            const int64_t l = own_[i];
            ++count_[l];
            for (int64_t j = 0; j < d_; ++j) sum[l * d_ + j] = sum[l * d_ + j] + x_[i * d_ + j];
        }
        for (int64_t l = 0; l < k_; ++l) {
            if (count_[l] == 0) return false;
            const double n = static_cast<double>(count_[l]);
            for (int64_t j = 0; j < d_; ++j) c_[l * d_ + j] = sum[l * d_ + j] / n;
        }
        for (int64_t l = 0; l < k_; ++l) sync_transposed(l);
        return true;
    }

    void refresh_factors(int64_t l) {
        const double n = static_cast<double>(count_[l]);
        add_[l] = n / (n + 1.0);
        remove_[l] = (count_[l] > 1) ? n / (n - 1.0) : std::numeric_limits<double>::infinity();
    }

    // The dimension-major copy of center l used by the vector scan.
    void sync_transposed(int64_t l) {
        if (scan_ == nullptr) return;
        for (int64_t j = 0; j < d_; ++j) ct_[static_cast<size_t>(j * k_ + l)] = c_[l * d_ + j];
    }

    void transfer(int64_t i, int64_t from, int64_t to) {
        const double nf = static_cast<double>(count_[from]);
        const double nt = static_cast<double>(count_[to]);
        const double* xi = &x_[i * d_];
        for (int64_t j = 0; j < d_; ++j) {
            double& cf = c_[from * d_ + j];
            double& ct = c_[to * d_ + j];
            cf = ((cf * nf) - xi[j]) / (nf - 1.0);
            ct = ((ct * nt) + xi[j]) / (nt + 1.0);
        }
        sync_transposed(from);
        sync_transposed(to);
        if (grid_scan_) {
            grid_.move(from, &c_[from * d_]);
            grid_.move(to, &c_[to * d_]);
        }

        --count_[from];
        ++count_[to];
        refresh_factors(from);
        refresh_factors(to);
    }

    int64_t m_, d_, k_, threads_;
    const InitialAssignment* assignment_;
    bool grid_scan_;
    CenterGrid grid_;
    std::vector<double> x_;  // m x d row-major
    std::vector<double> c_;  // k x d row-major
    scan::ScanFn scan_ = scan::selected();
    std::vector<double> ct_; // with scan_: the centers d x k (dimension-major)
    std::vector<int64_t> own_, second_, count_;
    std::vector<double> add_, remove_;
};

bool all_finite(const double* v, int64_t n) {
    for (int64_t i = 0; i < n; ++i)
        if (!std::isfinite(v[i])) return false;
    return true;
}

Status fail(Diagnostics* diag, Status s, const char* message) {
    if (diag) diag->message = message;
    return s;
}

const char kNotDistinct[] = "k-means: some initial centers are equal. Give distinct centers";
const char kMoreThanPoints[] = "k-means: more centers requested than there are data points";
const char kCountRange[] =
    "k-means: the number of centers must be at least 1 and below the number of data points";
const char kEmptyCluster[] =
    "k-means: a cluster lost all its points. Choose other initial centers";
const char kMoreThanDistinct[] = "k-means: fewer distinct data points than requested centers";

bool any_duplicated_rows(const double* m, int64_t rows, int64_t cols) {
    std::vector<uint8_t> dup(static_cast<size_t>(rows));
    reference_rng::duplicated_rows(m, rows, cols, dup.data());
    for (uint8_t f : dup)
        if (f) return true;
    return false;
}

Status hartigan_wong_impl(const double* x, int64_t m, int64_t d, const double* centers,
                          int64_t k, int32_t iter_max, Result* out, Diagnostics* diag,
                          int64_t threads = 1, const InitialAssignment* assignment = nullptr) {
    if (out == nullptr || m < 0 || d < 0 || k < 0) return Status::invalid_argument;
    if ((m > 0 && d > 0 && x == nullptr) || (k > 0 && d > 0 && centers == nullptr))
        return Status::invalid_argument;
    if (d < 1 || k < 1 || iter_max < 1) return Status::unsupported;
    if (!all_finite(x, m * d) || !all_finite(centers, k * d)) return Status::unsupported;
    if (any_duplicated_rows(centers, k, d)) return fail(diag, Status::reference_error, kNotDistinct);
    if (k > m) return fail(diag, Status::reference_error, kMoreThanPoints);
    if (k == 1) return Status::unsupported;  // a single center is outside the scope
    if (k >= m) return fail(diag, Status::reference_error, kCountRange);
    HartiganWong engine(x, m, d, centers, k, threads, assignment);
    int32_t iter = 0, ifault = 0;
    if (!engine.run(iter_max, &iter, &ifault))
        return fail(diag, Status::reference_error, kEmptyCluster);
    engine.finish(out);
    out->iter = iter;
    out->ifault = ifault;
    if (diag) {
        if (ifault == kIfaultNotConverged) {
            diag->warnings.push_back("k-means stopped without converging after " +
                                     std::to_string(iter_max) +
                                     (iter_max == 1 ? " iteration" : " iterations"));
        } else if (ifault == kIfaultStepLimit) {
            diag->warnings.push_back(
                "k-means stopped early: the quick-transfer stage reached its limit of " +
                std::to_string(50 * m) + " steps");
        }
    }
    return Status::ok;
}

Status kmeans_number_impl(const double* x, int64_t m, int64_t d, int64_t k, int32_t iter_max,
                          reference_rng::RngState* state, Result* out, Diagnostics* diag,
                          int64_t threads = 1, const InitialAssignment* assignment = nullptr) {
    if (out == nullptr || state == nullptr || m < 0 || d < 0) return Status::invalid_argument;
    if (m > 0 && d > 0 && x == nullptr) return Status::invalid_argument;
    if (k == 0) return fail(diag, Status::reference_error, kCountRange);
    if (k < 0 || d < 1 || iter_max < 1) return Status::unsupported;
    if (k == 1) return Status::unsupported;  // single center, as above
    if (!all_finite(x, m * d)) return Status::unsupported;
    if (m > INT32_MAX) return Status::unsupported;
    std::vector<int32_t> pick(static_cast<size_t>(k));
    Status s = state->sample_indices(m, k, pick.data(), diag);
    if (s != Status::ok) return s;
    std::vector<double> centers(static_cast<size_t>(k * d));
    std::vector<int64_t> rows(static_cast<size_t>(k));
    auto take_rows = [&]() {
        for (int64_t r = 0; r < k; ++r)
            for (int64_t j = 0; j < d; ++j) centers[r + k * j] = x[rows[r] + m * j];
    };
    for (int64_t r = 0; r < k; ++r) rows[r] = pick[r] - 1;
    take_rows();
    if (any_duplicated_rows(centers.data(), k, d)) {
        std::vector<int64_t> distinct;
        s = reference_rng::unique_rows(x, m, d, &distinct);
        if (s != Status::ok) return s;
        const int64_t u = static_cast<int64_t>(distinct.size());
        if (u < k) return fail(diag, Status::reference_error, kMoreThanDistinct);
        s = state->sample_indices(u, k, pick.data(), diag);
        if (s != Status::ok) return s;
        for (int64_t r = 0; r < k; ++r) rows[r] = distinct[pick[r] - 1];
        take_rows();
    }
    return hartigan_wong_impl(x, m, d, centers.data(), k, iter_max, out, diag, threads, assignment);
}

}  // namespace

Status hartigan_wong(const double* x, int64_t m, int64_t d, const double* centers, int64_t k,
                     int32_t iter_max, Result* out, Diagnostics* diagnostics, int64_t threads) {
    try {
        return hartigan_wong_impl(x, m, d, centers, k, iter_max, out, diagnostics, threads);
    } catch (...) {
        return Status::internal_error;
    }
}

Status kmeans_number(const double* x, int64_t m, int64_t d, int64_t k, int32_t iter_max,
                     reference_rng::RngState* state, Result* out, Diagnostics* diagnostics,
                     int64_t threads) {
    try {
        return kmeans_number_impl(x, m, d, k, iter_max, state, out, diagnostics, threads);
    } catch (...) {
        return Status::internal_error;
    }
}

Status monocle_kmeans(const double* x, int64_t m, int64_t d, int64_t k, int32_t iter_max,
                      double jitter_sd, reference_rng::RngState* state, Result* out, MonocleTrace* trace,
                      Diagnostics* diagnostics, int64_t threads, const InitialAssignment* assignment) {
    try {
        if (out == nullptr || state == nullptr || x == nullptr || m < 1 || d < 1)
            return Status::invalid_argument;
        if (k < 1 || !std::isfinite(jitter_sd) || !(jitter_sd > 0.0)) return Status::unsupported;
        if (!all_finite(x, m * d)) return Status::unsupported;
        MonocleTrace local;
        MonocleTrace& t = trace ? *trace : local;
        t = MonocleTrace();
        // Seed rows: k evenly spaced values from 1 to m, truncated toward zero.
        t.seed_rows.assign(static_cast<size_t>(k), 1);
        if (k >= 2 && m > 1) {
            const double delta = (static_cast<double>(m) - 1.0) / static_cast<double>(k - 1);
            for (int64_t i = 1; i < k - 1; ++i)
                t.seed_rows[i] = static_cast<int32_t>(std::trunc(1.0 + (static_cast<double>(i) * delta)));
            t.seed_rows[k - 1] = static_cast<int32_t>(m);
        }
        // Jitter of k * d normal draws with standard deviation jitter_sd, added in column-major order.
        t.jitter.assign(static_cast<size_t>(k * d), 0.0);
        Status s = reference_rng::draw_normals(state, k * d, 0.0, jitter_sd, t.jitter.data());
        if (s != Status::ok) return s;
        t.centers_in.assign(static_cast<size_t>(k * d), 0.0);
        for (int64_t r = 0; r < k; ++r)
            for (int64_t j = 0; j < d; ++j)
                t.centers_in[r + k * j] = x[(t.seed_rows[r] - 1) + m * j] + t.jitter[r + k * j];
        t.state_before_kmeans.assign(reference_rng::kStateWords, 0);
        state->to_vector(t.state_before_kmeans.data());
        Diagnostics first;
        s = hartigan_wong_impl(x, m, d, t.centers_in.data(), k, iter_max, out, &first, threads, assignment);
        if (s != Status::reference_error) {
            if (diagnostics && s == Status::ok)
                diagnostics->warnings.insert(diagnostics->warnings.end(), first.warnings.begin(),
                                             first.warnings.end());
            return s;
        }
        t.retried = true;  // Monocle's error handler: kmeans(x, centers = k)
        return kmeans_number_impl(x, m, d, k, iter_max, state, out, diagnostics, threads, assignment);
    } catch (...) {
        return Status::internal_error;
    }
}

}  // namespace tnx_traj::kmeans
