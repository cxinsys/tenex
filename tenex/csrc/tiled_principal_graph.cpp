// Tiled approximate SimplePPT core: host steps and the CPU engine (see
// tiled_principal_graph.h).
#include "tiled_principal_graph.h"

#include <ATen/Parallel.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "host_worker_threads.h"
#include "portable_int128.h"
#include "pseudotime_memory.h"
#include "tiled_principal_graph_core.h"
#include "tiled_soft_kernels.h"
#include "trajectory/common/coordinate_range.h"

namespace tnx_pt::tiled_graph {
namespace {

// Seed cells of the Lloyd iterations: round(linspace(0, n - 1, k)) with the formula of
// torch.linspace (the first half counted from the start, the second from the end) and
// rounding half to even, as the dense path seeds them.
std::vector<int64_t> seed_cells(int64_t n, int64_t k) {
    const double start = 0.0;
    const double end = static_cast<double>(n - 1);
    const double step = (end - start) / static_cast<double>(k - 1);
    const int64_t halfway = k / 2;
    std::vector<int64_t> seeds(static_cast<size_t>(k));
    for (int64_t i = 0; i < k; ++i) {
        const double value = i < halfway ? start + step * static_cast<double>(i)
                                         : end - step * static_cast<double>(k - i - 1);
        seeds[static_cast<size_t>(i)] = static_cast<int64_t>(std::nearbyint(value));
    }
    return seeds;
}

// Squared diagonal of the box lo..hi after it is widened to the given points (count rows of
// d coordinates): the squared spans added in coordinate order. Every squared distance
// between points of the box is finite when it is inside the range of
// trajectory/common/coordinate_range.h. A span that is not finite gives +inf.
double squared_diagonal(const double* lo, const double* hi, const double* points, int64_t count,
                        int64_t d) {
    double sum = 0.0;
    for (int64_t t = 0; t < d; ++t) {
        double low = lo[t], high = hi[t];
        for (int64_t j = 0; j < count; ++j) {
            const double value = points[j * d + t];
            low = value < low ? value : low;
            high = value > high ? value : high;
        }
        const double span = high - low;
        sum = sum + span * span;
    }
    return sum;
}

// Sum convention over a sequence of per-cell terms (tiled_principal_graph_core.h).
double chunked_sum(const double* terms, int64_t n) {
    double total = 0.0;
    for (int64_t c0 = 0; c0 < n; c0 += kChunkCells) {
        const int64_t c1 = std::min(n, c0 + kChunkCells);
        double chunk = 0.0;
        for (int64_t i = c0; i < c1; ++i) chunk = chunk + terms[i];
        total = total + chunk;
    }
    return total;
}

// Solve Q C = gamma B for the principal points, Q = 2 (D - A) + gamma diag(s), with A the
// adjacency of the tree (forest) and D its degrees. Q has the sparsity of the tree, so
// Gaussian elimination from the leaves creates no fill: O(K D) operations. Each component
// is ordered breadth-first from its smallest vertex (neighbors in increasing order); the
// vertices are eliminated into their parents in the reverse of that order and solved in
// that order. Q is symmetric positive definite when every component has some positive s.
std::vector<double> solve_tree(const tnx_traj::mst::PointTree& tree, const std::vector<double>& s,
                               const std::vector<double>& b, double gamma, int64_t k, int64_t d) {
    std::vector<double> q(static_cast<size_t>(k));
    std::vector<double> rhs(static_cast<size_t>(k * d));
    for (int64_t j = 0; j < k; ++j) {
        const double degree = static_cast<double>(tree.adjacency[static_cast<size_t>(j)].size());
        q[static_cast<size_t>(j)] = 2.0 * degree + gamma * s[static_cast<size_t>(j)];
        for (int64_t t = 0; t < d; ++t)
            rhs[static_cast<size_t>(j * d + t)] = gamma * b[static_cast<size_t>(j * d + t)];
    }
    std::vector<int64_t> order, parent(static_cast<size_t>(k), -1);
    std::vector<unsigned char> seen(static_cast<size_t>(k), 0);
    order.reserve(static_cast<size_t>(k));
    for (int64_t root = 0; root < k; ++root) {
        if (seen[static_cast<size_t>(root)]) continue;
        seen[static_cast<size_t>(root)] = 1;
        size_t head = order.size();
        order.push_back(root);
        while (head < order.size()) {
            const int64_t u = order[head++];
            for (int64_t v : tree.adjacency[static_cast<size_t>(u)]) {
                if (seen[static_cast<size_t>(v)]) continue;
                seen[static_cast<size_t>(v)] = 1;
                parent[static_cast<size_t>(v)] = u;
                order.push_back(v);
            }
        }
    }
    auto check_pivot = [](double pivot) {
        if (!(pivot > 0.0) || !std::isfinite(pivot))
            throw std::runtime_error(
                "the principal graph update is singular: a component of the principal graph "
                "has no soft assignment");
    };
    for (size_t position = order.size(); position-- > 0;) {
        const int64_t v = order[position];
        const int64_t p = parent[static_cast<size_t>(v)];
        if (p < 0) continue;
        check_pivot(q[static_cast<size_t>(v)]);
        const double g = 2.0 / q[static_cast<size_t>(v)];
        q[static_cast<size_t>(p)] = q[static_cast<size_t>(p)] - 2.0 * g;
        for (int64_t t = 0; t < d; ++t)
            rhs[static_cast<size_t>(p * d + t)] =
                rhs[static_cast<size_t>(p * d + t)] + g * rhs[static_cast<size_t>(v * d + t)];
    }
    std::vector<double> centers(static_cast<size_t>(k * d));
    for (const int64_t v : order) {
        const int64_t p = parent[static_cast<size_t>(v)];
        const double pivot = q[static_cast<size_t>(v)];
        check_pivot(pivot);
        for (int64_t t = 0; t < d; ++t) {
            const double value = p < 0 ? rhs[static_cast<size_t>(v * d + t)]
                                       : rhs[static_cast<size_t>(v * d + t)] +
                                             2.0 * centers[static_cast<size_t>(p * d + t)];
            centers[static_cast<size_t>(v * d + t)] = value / pivot;
        }
    }
    return centers;
}

tnx_traj::mst::PointTree spanning_tree(Engine* engine, const std::vector<double>& centers,
                                       int64_t k, int64_t d) {
    tnx_traj::mst::PointTree tree;
    if (engine->spanning_tree(centers, &tree)) return tree;
    tnx_traj::Diagnostics diagnostics;
    const tnx_traj::Status status =
        tnx_traj::mst::points_spanning_tree_ordered(centers.data(), k, d, &tree, &diagnostics);
    // The points of the tiled path are finite here, so a reference error is the one of points
    // without any positive squared distance: an input error, as on the dense path.
    if (status == tnx_traj::Status::reference_error)
        throw std::invalid_argument(
            "principal graph spanning tree: all principal points coincide (their squared "
            "distances are zero, as for identical cells or for coordinate differences below about "
            "1.5e-162), so their spanning tree is not defined. Remove duplicate cells or rescale "
            "the embedding");
    if (status != tnx_traj::Status::ok)
        throw std::runtime_error("principal graph spanning tree: " + diagnostics.message);
    return tree;
}

// The principal graph needs a tree that joins every principal point. Zero squared distances are
// no edges, and coinciding points are joined through the other points, so the tree is a forest
// only when the positive squared distances do not join the points: a coordinate difference below
// about 1.5e-162 has a zero square although the points differ, and such zero distances are not
// transitive. Such points raise ValueError, as on the dense path.
void require_spanning(const tnx_traj::mst::PointTree& tree, int64_t k) {
    if (static_cast<int64_t>(tree.edges.size()) != k - 1)
        throw std::invalid_argument(
            "principal graph spanning tree: the positive squared distances of the principal "
            "points do not join all of them (coordinate differences below about 1.5e-162 have a "
            "zero square although the points differ), so their spanning tree is not defined. "
            "Rescale the embedding");
}

// ---------------------------------------------------------------------------------------
// CPU engine. The cells (once) and the centers (each call) are ordered along the Morton curve
// of tiled_principal_graph_core.h, in groups of 32 cells and buckets of 32 centers with their
// bounding boxes, as on the GPU. The bounds of tiled_principal_graph_core.h then skip the
// centers that cannot be the nearest one of a cell, the soft weights that are exactly zero and
// the edges that cannot be the closest edge of a cell. Every output element is computed by one
// thread with the arithmetic and the order of summation of the full scans (a sum runs in cell
// or center index order and skips only terms that are exactly zero), so neither the order,
// the pruning nor the thread count changes the bits.

constexpr int64_t kGroup = 32;   // cells of a group; centers or edges of a bucket
static_assert(kGroup == soft_kernels::kBucketSlots, "the nearest-center kernels take buckets of 32");
constexpr int64_t kMaxPackedDims = 16;   // larger d searches with the loop below

// Points in spatial order: sorted by (Morton key, index), in buckets of kGroup with boxes.
struct SpatialBuckets {
    std::vector<int64_t> ids;      // index of the point in each slot
    std::vector<unsigned> keys;    // Morton key of each slot, ascending
    std::vector<double> boxes;     // buckets x 2d: lo, hi
    int64_t count = 0, buckets = 0;

    // The bucket whose keys reach `key`, to start a search near a point.
    int64_t home(unsigned key) const {
        const int64_t slot = std::lower_bound(keys.begin(), keys.end(), key) - keys.begin();
        return std::min(slot, count - 1) / kGroup;
    }
};

class CpuEngine final : public Engine {
public:
    CpuEngine(const torch::Tensor& x, int64_t k, double sigma)
        : x_(x), data_(x.data_ptr<double>()), n_(x.size(0)), d_(x.size(1)), k_(k), sigma_(sigma),
          gap_(underflow_gap(sigma)), groups_((n_ + kGroup - 1) / kGroup),
          assignment_(static_cast<size_t>(n_)), nearest_(static_cast<size_t>(n_)),
          minimum_(static_cast<size_t>(n_)), normalizer_(static_cast<size_t>(n_)),
          kernels_(&soft_kernels::select()) {
        // Box of the cells, Morton order of the cells and the box of every group.
        cell_box_.assign(static_cast<size_t>(2 * d_), 0.0);
        for (int64_t t = 0; t < d_; ++t) {
            double lo = data_[t], hi = data_[t];
            for (int64_t i = 1; i < n_; ++i) {
                lo = std::min(lo, data_[i * d_ + t]);
                hi = std::max(hi, data_[i * d_ + t]);
            }
            cell_box_[static_cast<size_t>(t)] = lo;
            cell_box_[static_cast<size_t>(d_ + t)] = hi;
        }
        std::vector<std::pair<unsigned, int64_t>> keyed(static_cast<size_t>(n_));
        for (int64_t i = 0; i < n_; ++i)
            keyed[static_cast<size_t>(i)] = {morton_key(data_ + i * d_, cell_box_.data(),
                                                        cell_box_.data() + d_, d_), i};
        std::sort(keyed.begin(), keyed.end());
        cell_order_.resize(static_cast<size_t>(n_));
        cell_keys_.resize(static_cast<size_t>(n_));
        group_boxes_.resize(static_cast<size_t>(groups_ * 2 * d_));
        for (int64_t s = 0; s < n_; ++s) {
            cell_keys_[static_cast<size_t>(s)] = keyed[static_cast<size_t>(s)].first;
            cell_order_[static_cast<size_t>(s)] = keyed[static_cast<size_t>(s)].second;
            extend_box(group_boxes_.data() + (s / kGroup) * 2 * d_,
                       data_ + keyed[static_cast<size_t>(s)].second * d_, s % kGroup == 0);
        }
    }

    void kmeans_sums(const std::vector<double>& centers, std::vector<double>* sums,
                     std::vector<int64_t>* counts) override {
        prepare(centers);
        const int64_t* hint = have_assignment_ ? assignment_.data() : nullptr;
        tnx_pt::bridge::parallel_for(0, groups_, 4, [&](int64_t g0, int64_t g1) {
            for (int64_t g = g0; g < g1; ++g) nearest_of_group(g, hint, assignment_.data(), nullptr);
        });
        have_assignment_ = true;
        sums->assign(static_cast<size_t>(k_ * d_), 0.0);
        counts->assign(static_cast<size_t>(k_), 0);
        std::vector<double> chunk(static_cast<size_t>(k_ * d_), 0.0);
        std::vector<unsigned char> touched_flag(static_cast<size_t>(k_), 0);
        std::vector<int64_t> touched;
        for (int64_t c0 = 0; c0 < n_; c0 += kChunkCells) {
            const int64_t c1 = std::min(n_, c0 + kChunkCells);
            for (int64_t i = c0; i < c1; ++i) {
                const int64_t j = assignment_[static_cast<size_t>(i)];
                if (!touched_flag[static_cast<size_t>(j)]) {
                    touched_flag[static_cast<size_t>(j)] = 1;
                    touched.push_back(j);
                }
                ++(*counts)[static_cast<size_t>(j)];
                for (int64_t t = 0; t < d_; ++t)
                    chunk[static_cast<size_t>(j * d_ + t)] =
                        chunk[static_cast<size_t>(j * d_ + t)] + data_[i * d_ + t];
            }
            for (const int64_t j : touched) {
                for (int64_t t = 0; t < d_; ++t) {
                    double& total = (*sums)[static_cast<size_t>(j * d_ + t)];
                    total = total + chunk[static_cast<size_t>(j * d_ + t)];
                    chunk[static_cast<size_t>(j * d_ + t)] = 0.0;
                }
                touched_flag[static_cast<size_t>(j)] = 0;
            }
            touched.clear();
        }
    }

    // m is the distance to the nearest center. Z adds the nonzero weights in center index
    // order over the centers of the candidate buckets of the group: a bucket is a candidate
    // unless box_distance_bound and underflow_gap show that the weight of each of its centers
    // is +0 for every cell of the group (its distance exceeds V and m is at most the largest
    // m of the group). The candidate buckets of each group are kept for soft_sums.
    double soft_normalizers(const std::vector<double>& centers) override {
        prepare(centers);
        const double* c = centers.data();
        std::vector<double> terms(static_cast<size_t>(n_));
        const int64_t* hint = have_nearest_ ? nearest_.data() : (have_assignment_ ? assignment_.data() : nullptr);
        group_buckets_.assign(static_cast<size_t>(groups_), {});
        tnx_pt::bridge::parallel_for(0, groups_, 4, [&](int64_t g0, int64_t g1) {
            std::vector<uint64_t> marked(static_cast<size_t>((k_ + 63) / 64));
            std::vector<double> packed, cell_values(static_cast<size_t>(kGroup * d_));
            std::vector<double> cell_minima(static_cast<size_t>(kGroup)), cell_sums(static_cast<size_t>(kGroup));
            for (int64_t g = g0; g < g1; ++g) {
                nearest_of_group(g, hint, nearest_.data(), minimum_.data());
                const int64_t s0 = g * kGroup, s1 = std::min(n_, s0 + kGroup);
                double top = -std::numeric_limits<double>::infinity();
                for (int64_t s = s0; s < s1; ++s)
                    top = std::max(top, minimum_[static_cast<size_t>(cell_order_[static_cast<size_t>(s)])]);
                const double* box = group_boxes_.data() + g * 2 * d_;
                std::vector<int32_t>& candidates = group_buckets_[static_cast<size_t>(g)];
                std::fill(marked.begin(), marked.end(), 0);
                for (int64_t b = 0; b < centers_.buckets; ++b) {
                    const double* bb = centers_.boxes.data() + b * 2 * d_;
                    const double bound = box_distance_bound(box, box + d_, bb, bb + d_, d_);
                    if (bound - top > gap_) continue;
                    candidates.push_back(static_cast<int32_t>(b));
                    const int64_t e = std::min(centers_.count, (b + 1) * kGroup);
                    for (int64_t slot = b * kGroup; slot < e; ++slot) {
                        const int64_t j = centers_.ids[static_cast<size_t>(slot)];
                        marked[static_cast<size_t>(j >> 6)] |= uint64_t{1} << (j & 63);
                    }
                }
                // The candidate centers in index order, their coordinates packed.
                packed.clear();
                for (size_t w = 0; w < marked.size(); ++w)
                    for (uint64_t bits = marked[w]; bits != 0; bits &= bits - 1) {
                        const int64_t j = static_cast<int64_t>(w * 64) + tnx_wide::count_trailing_zeros64(bits);
                        packed.insert(packed.end(), c + j * d_, c + (j + 1) * d_);
                    }
                const int64_t listed = static_cast<int64_t>(packed.size()) / d_;
                const int64_t count = s1 - s0;
                for (int64_t q = 0; q < count; ++q) {
                    const int64_t i = cell_order_[static_cast<size_t>(s0 + q)];
                    std::copy(data_ + i * d_, data_ + (i + 1) * d_, cell_values.data() + q * d_);
                    cell_minima[static_cast<size_t>(q)] = minimum_[static_cast<size_t>(i)];
                }
                kernels_->normalizers(cell_values.data(), cell_minima.data(), count, packed.data(), listed,
                                      d_, sigma_, gap_, cell_sums.data());
                for (int64_t q = 0; q < count; ++q) {
                    const int64_t i = cell_order_[static_cast<size_t>(s0 + q)];
                    const double normalizer = cell_sums[static_cast<size_t>(q)];
                    normalizer_[static_cast<size_t>(i)] = normalizer;
                    terms[static_cast<size_t>(i)] =
                        soft_objective_term(normalizer, cell_minima[static_cast<size_t>(q)], sigma_);
                }
            }
        });
        have_nearest_ = true;
        soft_valid_ = true;
        return chunked_sum(terms.data(), n_);
    }

    bool every_normalizer_equals(double value) override {
        for (const double normalizer : normalizer_)
            if (normalizer != value) return false;
        return true;
    }

    // Sums of the centers of one bucket over the cells of its candidate groups (those of the
    // last soft_normalizers, with the same centers), less the cells whose weight is +0 for
    // every center of the bucket by box_distance_bound and underflow_gap; the cells in index
    // order. Each chunk sum adds its cells in order from +0 and the total adds the chunk sums
    // in chunk order; a chunk without a cell here adds +0, which changes nothing (the sums
    // start at +0 and never become -0).
    void soft_sums(const std::vector<double>& centers, std::vector<double>* s,
                   std::vector<double>* b) override {
        prepare(centers);
        if (!soft_valid_)
            throw std::logic_error("principal graph: internal error: the soft assignment sums were asked for other principal points than its normalizers");
        const double* c = centers.data();
        s->assign(static_cast<size_t>(k_), 0.0);
        b->assign(static_cast<size_t>(k_ * d_), 0.0);
        // Candidate groups of every bucket.
        std::vector<int64_t> offsets(static_cast<size_t>(centers_.buckets + 1), 0);
        for (const auto& candidates : group_buckets_)
            for (const int32_t bucket : candidates) ++offsets[static_cast<size_t>(bucket) + 1];
        for (int64_t bucket = 0; bucket < centers_.buckets; ++bucket)
            offsets[static_cast<size_t>(bucket + 1)] += offsets[static_cast<size_t>(bucket)];
        std::vector<int64_t> fill(offsets.begin(), offsets.end() - 1);
        std::vector<int64_t> groups_of(static_cast<size_t>(offsets.back()));
        for (int64_t g = 0; g < groups_; ++g)
            for (const int32_t bucket : group_buckets_[static_cast<size_t>(g)])
                groups_of[static_cast<size_t>(fill[static_cast<size_t>(bucket)]++)] = g;
        const int64_t width = d_ + 1;
        tnx_pt::bridge::parallel_for(0, centers_.buckets, 1, [&](int64_t b0, int64_t b1) {
            std::vector<int64_t> cells, chunks;
            std::vector<double> packed, local, total;
            std::vector<uint64_t> marked(static_cast<size_t>((n_ + 63) / 64), 0);   // cells, in index order
            for (int64_t bucket = b0; bucket < b1; ++bucket) {
                const double* bb = centers_.boxes.data() + bucket * 2 * d_;
                int64_t low_word = static_cast<int64_t>(marked.size()), high_word = -1;
                for (int64_t q = offsets[static_cast<size_t>(bucket)]; q < offsets[static_cast<size_t>(bucket + 1)]; ++q) {
                    const int64_t g = groups_of[static_cast<size_t>(q)];
                    const int64_t e = std::min(n_, (g + 1) * kGroup);
                    for (int64_t slot = g * kGroup; slot < e; ++slot) {
                        const int64_t i = cell_order_[static_cast<size_t>(slot)];
                        const double* xi = data_ + i * d_;
                        const double bound = box_distance_bound(xi, xi, bb, bb + d_, d_);
                        if (bound - minimum_[static_cast<size_t>(i)] > gap_) continue;
                        marked[static_cast<size_t>(i >> 6)] |= uint64_t{1} << (i & 63);
                        low_word = std::min(low_word, i >> 6);
                        high_word = std::max(high_word, i >> 6);
                    }
                }
                cells.clear();
                for (int64_t w = low_word; w <= high_word; ++w) {
                    for (uint64_t bits = marked[static_cast<size_t>(w)]; bits != 0; bits &= bits - 1)
                        cells.push_back(w * 64 + tnx_wide::count_trailing_zeros64(bits));
                    marked[static_cast<size_t>(w)] = 0;
                }
                // The cells in index order, packed: coordinates, m and Z.
                const int64_t stride = d_ + 2;
                packed.resize(cells.size() * static_cast<size_t>(stride));
                for (size_t q = 0; q < cells.size(); ++q) {
                    const int64_t i = cells[q];
                    std::copy(data_ + i * d_, data_ + (i + 1) * d_, packed.data() + q * stride);
                    packed[q * stride + static_cast<size_t>(d_)] = minimum_[static_cast<size_t>(i)];
                    packed[q * stride + static_cast<size_t>(d_ + 1)] = normalizer_[static_cast<size_t>(i)];
                }
                const int64_t first = bucket * kGroup, members = std::min(centers_.count, first + kGroup) - first;
                local.resize(static_cast<size_t>(members * d_));
                for (int64_t m = 0; m < members; ++m) {
                    const int64_t j = centers_.ids[static_cast<size_t>(first + m)];
                    std::copy(c + j * d_, c + (j + 1) * d_, local.data() + m * d_);
                }
                // Each cell once for all centers of the bucket; every center keeps its own
                // chunk sum and total, in cell order.
                chunks.resize(cells.size());
                for (size_t q = 0; q < cells.size(); ++q) chunks[q] = cells[q] / kChunkCells;
                total.assign(static_cast<size_t>(members * width), 0.0);
                kernels_->bucket_sums(packed.data(), chunks.data(), static_cast<int64_t>(cells.size()),
                                      local.data(), members, d_, sigma_, gap_, total.data());
                for (int64_t member = 0; member < members; ++member) {
                    const int64_t j = centers_.ids[static_cast<size_t>(first + member)];
                    (*s)[static_cast<size_t>(j)] = total[static_cast<size_t>(member * width)];
                    for (int64_t t = 0; t < d_; ++t)
                        (*b)[static_cast<size_t>(j * d_ + t)] = total[static_cast<size_t>(member * width + 1 + t)];
                }
            }
        });
    }

    // Boruvka rounds: each component adds its smallest edge to another component under the
    // order of the edges by (weight, smaller index, larger index), the tree of
    // points_spanning_tree_ordered. For a center u the search finds the smallest (weight, v)
    // over the centers v of other components (zero weights are no edge): first over the
    // buckets next to its own, which gives every component a bound (its smallest weight found),
    // then over the other buckets, skipping those that box_distance_bound shows to be farther
    // from u than min(the minimum of u, the bound of its component). A skipped edge is heavier
    // than an edge already found from the same component, so it can be neither the smallest
    // edge of the component nor equal to it.
    bool spanning_tree(const std::vector<double>& centers, tnx_traj::mst::PointTree* tree) override {
        prepare(centers);
        const int64_t k = k_, buckets = centers_.buckets;
        constexpr int64_t kNone = std::numeric_limits<int64_t>::max();
        std::vector<int64_t> parent(static_cast<size_t>(k)), comp(static_cast<size_t>(k));
        for (int64_t u = 0; u < k; ++u) parent[static_cast<size_t>(u)] = u;
        auto find = [&](int64_t u) {
            while (parent[static_cast<size_t>(u)] != u) {
                parent[static_cast<size_t>(u)] = parent[static_cast<size_t>(parent[static_cast<size_t>(u)])];
                u = parent[static_cast<size_t>(u)];
            }
            return u;
        };
        std::vector<int64_t> uniform(static_cast<size_t>(buckets));
        std::vector<double> best(static_cast<size_t>(k)), bound_of(static_cast<size_t>(k));
        std::vector<int64_t> arg(static_cast<size_t>(k));   // by slot
        std::vector<tnx_traj::mst::Edge> edges;
        int64_t components = k;
        const double* coords = slot_coords_.data();
        auto visit = [&](int64_t slot, int64_t bucket) {
            const double* p = coords + slot * d_;
            const int64_t mine = comp[static_cast<size_t>(slot)];
            const int64_t e = std::min(k, (bucket + 1) * kGroup);
            double w_best = best[static_cast<size_t>(slot)];
            int64_t v_best = arg[static_cast<size_t>(slot)];
            for (int64_t t = bucket * kGroup; t < e; ++t) {
                if (comp[static_cast<size_t>(t)] == mine) continue;
                const double w = squared_distance(p, coords + t * d_, d_);
                if (w == 0.0) continue;                          // equal points: no edge
                const int64_t v = centers_.ids[static_cast<size_t>(t)];
                if (w < w_best || (w == w_best && v < v_best)) {
                    w_best = w;
                    v_best = v;
                }
            }
            best[static_cast<size_t>(slot)] = w_best;
            arg[static_cast<size_t>(slot)] = v_best;
        };
        while (components > 1) {
            for (int64_t slot = 0; slot < k; ++slot)
                comp[static_cast<size_t>(slot)] = find(centers_.ids[static_cast<size_t>(slot)]);
            for (int64_t bucket = 0; bucket < buckets; ++bucket) {
                const int64_t e = std::min(k, (bucket + 1) * kGroup);
                int64_t c = comp[static_cast<size_t>(bucket * kGroup)];
                for (int64_t t = bucket * kGroup + 1; t < e && c >= 0; ++t)
                    if (comp[static_cast<size_t>(t)] != c) c = -1;
                uniform[static_cast<size_t>(bucket)] = c;
            }
            std::fill(best.begin(), best.end(), std::numeric_limits<double>::infinity());
            std::fill(arg.begin(), arg.end(), kNone);
            tnx_pt::bridge::parallel_for(0, buckets, 4, [&](int64_t b0, int64_t b1) {
                for (int64_t h = b0; h < b1; ++h) {
                    const int64_t e = std::min(k, (h + 1) * kGroup);
                    for (int64_t slot = h * kGroup; slot < e; ++slot)
                        for (int64_t bucket = std::max<int64_t>(0, h - 1); bucket <= std::min(buckets - 1, h + 1); ++bucket)
                            visit(slot, bucket);
                }
            });
            std::vector<double> component_bound(static_cast<size_t>(k), std::numeric_limits<double>::infinity());
            for (int64_t slot = 0; slot < k; ++slot) {
                if (arg[static_cast<size_t>(slot)] == kNone) continue;
                double& bound = component_bound[static_cast<size_t>(comp[static_cast<size_t>(slot)])];
                bound = std::min(bound, best[static_cast<size_t>(slot)]);
            }
            tnx_pt::bridge::parallel_for(0, buckets, 1, [&](int64_t b0, int64_t b1) {
                for (int64_t h = b0; h < b1; ++h) {
                    const int64_t e = std::min(k, (h + 1) * kGroup);
                    const double* hb = centers_.boxes.data() + h * 2 * d_;
                    auto limit_of = [&](int64_t slot) {
                        return std::min(best[static_cast<size_t>(slot)],
                                        component_bound[static_cast<size_t>(comp[static_cast<size_t>(slot)])]);
                    };
                    double limit = -std::numeric_limits<double>::infinity();
                    for (int64_t slot = h * kGroup; slot < e; ++slot) limit = std::max(limit, limit_of(slot));
                    for (int64_t bucket = 0; bucket < buckets; ++bucket) {
                        if (bucket >= h - 1 && bucket <= h + 1) continue;
                        const int64_t same = uniform[static_cast<size_t>(h)];
                        if (same >= 0 && uniform[static_cast<size_t>(bucket)] == same) continue;
                        const double* bb = centers_.boxes.data() + bucket * 2 * d_;
                        if (box_distance_bound(hb, hb + d_, bb, bb + d_, d_) > limit) continue;
                        for (int64_t slot = h * kGroup; slot < e; ++slot) {
                            const double* p = coords + slot * d_;
                            if (box_distance_bound(p, p, bb, bb + d_, d_) > limit_of(slot)) continue;
                            visit(slot, bucket);
                        }
                        limit = -std::numeric_limits<double>::infinity();
                        for (int64_t slot = h * kGroup; slot < e; ++slot) limit = std::max(limit, limit_of(slot));
                    }
                }
            });
            // The smallest edge of every component under (weight, smaller index, larger index).
            std::vector<int64_t> pick(static_cast<size_t>(k), -1);
            std::vector<std::pair<int64_t, int64_t>> ends(static_cast<size_t>(k));
            auto less = [&](int64_t x, int64_t y) {   // slots
                const double wx = best[static_cast<size_t>(x)], wy = best[static_cast<size_t>(y)];
                if (wx != wy) return wx < wy;
                return ends[static_cast<size_t>(x)] < ends[static_cast<size_t>(y)];
            };
            for (int64_t slot = 0; slot < k; ++slot) {
                const int64_t v = arg[static_cast<size_t>(slot)];
                if (v == kNone) continue;
                const int64_t u = centers_.ids[static_cast<size_t>(slot)];
                ends[static_cast<size_t>(slot)] = {std::min(u, v), std::max(u, v)};
                int64_t& chosen = pick[static_cast<size_t>(comp[static_cast<size_t>(slot)])];
                if (chosen < 0 || less(slot, chosen)) chosen = slot;
            }
            bool merged = false;
            for (int64_t c = 0; c < k; ++c) {
                const int64_t slot = pick[static_cast<size_t>(c)];
                if (slot < 0) continue;
                const auto [low, high] = ends[static_cast<size_t>(slot)];
                const int64_t a = find(low), z = find(high);
                if (a == z) continue;                            // chosen by both components
                parent[static_cast<size_t>(std::max(a, z))] = std::min(a, z);
                edges.push_back(tnx_traj::mst::Edge{low, high, -1, best[static_cast<size_t>(slot)]});
                --components;
                merged = true;
            }
            if (!merged) break;                                  // no edge leaves any component
        }
        if (edges.empty()) return false;
        *tree = tree_from_edges(edges, k);
        return true;
    }

    // Closest edge of every cell: the first minimum of the scan of all edges in index order
    // (the smallest edge index among the smallest squared distances; edge 0 and fraction 0
    // when no distance is below +inf). The edges are in buckets along the Morton curve of their
    // midpoints, with boxes widened to hold every point that edge_projection can compute on
    // them (2^-48 (|a| + |ab|) + 2^-1000 per coordinate, more than the rounding of a + t ab,
    // at most 2^-51 (|a| + |ab|)). A bucket is skipped for a cell when box_distance_bound shows
    // that each of its edges is farther than the current minimum of the cell.
    void project(const std::vector<double>& a, const std::vector<double>& ab,
                 const std::vector<double>& len2, torch::Tensor* best_edge,
                 torch::Tensor* best_fraction, torch::Tensor* best_d2) override {
        const int64_t e_count = static_cast<int64_t>(len2.size());
        SpatialBuckets edges;
        edges.count = e_count;
        edges.buckets = (e_count + kGroup - 1) / kGroup;
        {
            std::vector<std::pair<unsigned, int64_t>> keyed(static_cast<size_t>(e_count));
            std::vector<double> mid(static_cast<size_t>(d_));
            for (int64_t e = 0; e < e_count; ++e) {
                for (int64_t t = 0; t < d_; ++t)
                    mid[static_cast<size_t>(t)] = a[static_cast<size_t>(e * d_ + t)] + 0.5 * ab[static_cast<size_t>(e * d_ + t)];
                keyed[static_cast<size_t>(e)] = {morton_key(mid.data(), cell_box_.data(), cell_box_.data() + d_, d_), e};
            }
            std::sort(keyed.begin(), keyed.end());
            edges.ids.resize(static_cast<size_t>(e_count));
            edges.keys.resize(static_cast<size_t>(e_count));
            edges.boxes.resize(static_cast<size_t>(edges.buckets * 2 * d_));
            for (int64_t s = 0; s < e_count; ++s) {
                const int64_t e = keyed[static_cast<size_t>(s)].second;
                edges.ids[static_cast<size_t>(s)] = e;
                edges.keys[static_cast<size_t>(s)] = keyed[static_cast<size_t>(s)].first;
                double* box = edges.boxes.data() + (s / kGroup) * 2 * d_;
                for (int64_t t = 0; t < d_; ++t) {
                    const double at = a[static_cast<size_t>(e * d_ + t)];
                    const double abt = ab[static_cast<size_t>(e * d_ + t)];
                    const double end = at + abt;
                    const double widen = (std::fabs(at) + std::fabs(abt)) * 0x1p-48 + 0x1p-1000;
                    const double low = std::min(at, end) - widen, high = std::max(at, end) + widen;
                    if (s % kGroup == 0 || low < box[t]) box[t] = low;
                    if (s % kGroup == 0 || high > box[d_ + t]) box[d_ + t] = high;
                }
            }
        }
        *best_edge = torch::zeros({n_}, x_.options().dtype(torch::kInt64));
        *best_fraction = torch::zeros({n_}, x_.options());
        *best_d2 = torch::empty({n_}, x_.options());
        int64_t* edge_out = best_edge->data_ptr<int64_t>();
        double* fraction_out = best_fraction->data_ptr<double>();
        double* d2_out = best_d2->data_ptr<double>();
        const double infinity = std::numeric_limits<double>::infinity();
        tnx_pt::bridge::parallel_for(0, groups_, 4, [&](int64_t g0, int64_t g1) {
            double best[kGroup], fraction[kGroup];
            int64_t arg[kGroup];
            for (int64_t g = g0; g < g1; ++g) {
                const int64_t s0 = g * kGroup, s1 = std::min(n_, s0 + kGroup), count = s1 - s0;
                for (int64_t q = 0; q < count; ++q) {
                    best[q] = infinity;
                    fraction[q] = 0.0;
                    arg[q] = 0;
                }
                auto visit = [&](int64_t bucket) {
                    const double* bb = edges.boxes.data() + bucket * 2 * d_;
                    const int64_t e1 = std::min(e_count, (bucket + 1) * kGroup);
                    for (int64_t q = 0; q < count; ++q) {
                        const double* xi = data_ + cell_order_[static_cast<size_t>(s0 + q)] * d_;
                        if (box_distance_bound(xi, xi, bb, bb + d_, d_) > best[q]) continue;
                        for (int64_t slot = bucket * kGroup; slot < e1; ++slot) {
                            const int64_t e = edges.ids[static_cast<size_t>(slot)];
                            double t;
                            const double value = edge_projection(xi, a.data() + e * d_, ab.data() + e * d_,
                                                                 len2[static_cast<size_t>(e)], d_, &t);
                            if (value < best[q] || (value == best[q] && value < infinity && e < arg[q])) {
                                best[q] = value;
                                arg[q] = e;
                                fraction[q] = t;
                            }
                        }
                    }
                };
                search_buckets(edges, g, count, best, visit);
                for (int64_t q = 0; q < count; ++q) {
                    const int64_t i = cell_order_[static_cast<size_t>(s0 + q)];
                    edge_out[i] = arg[q];
                    fraction_out[i] = fraction[q];
                    d2_out[i] = best[q];
                }
            }
        });
    }

private:
    void extend_box(double* box, const double* p, bool first) const {
        for (int64_t t = 0; t < d_; ++t) {
            if (first || p[t] < box[t]) box[t] = p[t];
            if (first || p[t] > box[d_ + t]) box[d_ + t] = p[t];
        }
    }

    // The centers of a call in spatial order; a call with the centers of the previous call
    // keeps the layout.
    void prepare(const std::vector<double>& centers) {
        if (layout_valid_ && centers == layout_centers_) return;
        std::vector<std::pair<unsigned, int64_t>> keyed(static_cast<size_t>(k_));
        for (int64_t j = 0; j < k_; ++j)
            keyed[static_cast<size_t>(j)] = {morton_key(centers.data() + j * d_, cell_box_.data(),
                                                        cell_box_.data() + d_, d_), j};
        std::sort(keyed.begin(), keyed.end());
        centers_.count = k_;
        centers_.buckets = (k_ + kGroup - 1) / kGroup;
        centers_.ids.resize(static_cast<size_t>(k_));
        centers_.keys.resize(static_cast<size_t>(k_));
        centers_.boxes.resize(static_cast<size_t>(centers_.buckets * 2 * d_));
        slot_coords_.resize(static_cast<size_t>(k_ * d_));
        for (int64_t s = 0; s < k_; ++s) {
            const int64_t j = keyed[static_cast<size_t>(s)].second;
            centers_.ids[static_cast<size_t>(s)] = j;
            centers_.keys[static_cast<size_t>(s)] = keyed[static_cast<size_t>(s)].first;
            for (int64_t t = 0; t < d_; ++t)
                slot_coords_[static_cast<size_t>(s * d_ + t)] = centers[static_cast<size_t>(j * d_ + t)];
            extend_box(centers_.boxes.data() + (s / kGroup) * 2 * d_, centers.data() + j * d_, s % kGroup == 0);
        }
        // The buckets coordinate-major for the nearest-center kernels (unused slots NaN, which
        // fails every comparison, with id INT64_MAX).
        bucket_coordinates_.assign(static_cast<size_t>(centers_.buckets * d_ * kGroup),
                                   std::numeric_limits<double>::quiet_NaN());
        bucket_ids_.assign(static_cast<size_t>(centers_.buckets * kGroup), std::numeric_limits<int64_t>::max());
        for (int64_t s = 0; s < k_; ++s) {
            const int64_t bucket = s / kGroup, lane = s % kGroup;
            bucket_ids_[static_cast<size_t>(bucket * kGroup + lane)] = centers_.ids[static_cast<size_t>(s)];
            for (int64_t t = 0; t < d_; ++t)
                bucket_coordinates_[static_cast<size_t>((bucket * d_ + t) * kGroup + lane)] =
                    slot_coords_[static_cast<size_t>(s * d_ + t)];
        }
        layout_centers_ = centers;
        layout_valid_ = true;
        soft_valid_ = false;
    }

    // Visits the buckets of `points` for the cells of group g: the home bucket of the group and
    // its two neighbors, then every other bucket unless box_distance_bound shows that it is
    // farther from the group than the largest current minimum of its cells (so it can hold
    // neither a minimum nor a value equal to one). visit(bucket) updates `best`.
    template <class Visit>
    void search_buckets(const SpatialBuckets& points, int64_t g, int64_t count, const double* best,
                        Visit&& visit) const {
        const int64_t home = points.home(cell_keys_[static_cast<size_t>(g * kGroup)]);
        const int64_t first = std::max<int64_t>(0, home - 1);
        const int64_t last = std::min(points.buckets - 1, home + 1);
        for (int64_t bucket = first; bucket <= last; ++bucket) visit(bucket);
        auto limit_of = [&]() {
            double limit = -std::numeric_limits<double>::infinity();
            for (int64_t q = 0; q < count; ++q) limit = std::max(limit, best[q]);
            return limit;
        };
        double limit = limit_of();
        const double* box = group_boxes_.data() + g * 2 * d_;
        for (int64_t bucket = 0; bucket < points.buckets; ++bucket) {
            if (bucket >= first && bucket <= last) continue;
            const double* bb = points.boxes.data() + bucket * 2 * d_;
            if (box_distance_bound(box, box + d_, bb, bb + d_, d_) > limit) continue;
            visit(bucket);
            limit = limit_of();
        }
    }

    // Nearest center of every cell of group g: the smallest (squared distance, center index),
    // which is the first minimum of the scan of all centers in index order. The search starts
    // from the center of `hint` when given (an upper bound of the minimum).
    void nearest_of_group(int64_t g, const int64_t* hint, int64_t* nearest, double* minimum) const {
        const int64_t s0 = g * kGroup, s1 = std::min(n_, s0 + kGroup), count = s1 - s0;
        double best[kGroup], cells[kGroup * kMaxPackedDims];
        int64_t arg[kGroup];
        unsigned char skip[kGroup];
        const bool packed = d_ <= kMaxPackedDims;
        for (int64_t q = 0; q < count; ++q) {
            const int64_t i = cell_order_[static_cast<size_t>(s0 + q)];
            if (packed) std::copy(data_ + i * d_, data_ + (i + 1) * d_, cells + q * d_);
            best[q] = std::numeric_limits<double>::infinity();
            arg[q] = k_;
            if (hint != nullptr) {
                const int64_t j = hint[i];
                best[q] = squared_distance(data_ + i * d_, layout_centers_.data() + j * d_, d_);
                arg[q] = j;
            }
        }
        auto visit = [&](int64_t bucket) {
            const double* bb = centers_.boxes.data() + bucket * 2 * d_;
            for (int64_t q = 0; q < count; ++q) {
                const double* xi = data_ + cell_order_[static_cast<size_t>(s0 + q)] * d_;
                skip[q] = box_distance_bound(xi, xi, bb, bb + d_, d_) > best[q];
            }
            if (packed) {
                kernels_->nearest_bucket(cells, count, skip,
                                         bucket_coordinates_.data() + bucket * d_ * kGroup,
                                         bucket_ids_.data() + bucket * kGroup, d_, best, arg);
                return;
            }
            const int64_t e = std::min(k_, (bucket + 1) * kGroup);
            for (int64_t q = 0; q < count; ++q) {
                if (skip[q]) continue;
                const double* xi = data_ + cell_order_[static_cast<size_t>(s0 + q)] * d_;
                for (int64_t slot = bucket * kGroup; slot < e; ++slot) {
                    const double value = squared_distance(xi, slot_coords_.data() + slot * d_, d_);
                    const int64_t j = centers_.ids[static_cast<size_t>(slot)];
                    if (value < best[q] || (value == best[q] && j < arg[q])) {
                        best[q] = value;
                        arg[q] = j;
                    }
                }
            }
        };
        search_buckets(centers_, g, count, best, visit);
        for (int64_t q = 0; q < count; ++q) {
            const int64_t i = cell_order_[static_cast<size_t>(s0 + q)];
            nearest[i] = arg[q];
            if (minimum != nullptr) minimum[i] = best[q];
        }
    }

    torch::Tensor x_;
    const double* data_;
    int64_t n_, d_, k_;
    double sigma_, gap_;
    int64_t groups_;
    std::vector<double> cell_box_, group_boxes_;
    std::vector<int64_t> cell_order_;
    std::vector<unsigned> cell_keys_;
    std::vector<int64_t> assignment_, nearest_;
    bool have_assignment_ = false, have_nearest_ = false;
    std::vector<double> minimum_, normalizer_;
    SpatialBuckets centers_;
    std::vector<double> slot_coords_, bucket_coordinates_;
    std::vector<int64_t> bucket_ids_;
    std::vector<double> layout_centers_;
    bool layout_valid_ = false, soft_valid_ = false;
    std::vector<std::vector<int32_t>> group_buckets_;   // candidate buckets of each group
    const soft_kernels::Kernels* kernels_;              // the soft-pass loops for this CPU
};

}  // namespace

std::unique_ptr<Engine> make_cpu_engine(const torch::Tensor& x, int64_t n_nodes, double sigma,
                                        int64_t /*tile_cells: the CPU engine folds one chunk at a time*/) {
    return std::make_unique<CpuEngine>(x, n_nodes, sigma);
}

tnx_traj::mst::PointTree tree_from_edges(const std::vector<tnx_traj::mst::Edge>& accepted,
                                         int64_t k) {
    tnx_traj::mst::PointTree tree;
    tree.adjacency.assign(static_cast<size_t>(k), {});
    tree.edges.reserve(accepted.size());
    for (const tnx_traj::mst::Edge& e : accepted) {
        const int64_t a = std::min(e.first, e.second);
        const int64_t b = std::max(e.first, e.second);
        tree.edges.push_back(tnx_traj::mst::Edge{a, b, -1, e.weight});
        tree.adjacency[static_cast<size_t>(a)].push_back(b);
        tree.adjacency[static_cast<size_t>(b)].push_back(a);
    }
    std::sort(tree.edges.begin(), tree.edges.end(),
              [](const tnx_traj::mst::Edge& x, const tnx_traj::mst::Edge& y) {
                  return x.first != y.first ? x.first < y.first : x.second < y.second;
              });
    for (auto& neighbors : tree.adjacency) std::sort(neighbors.begin(), neighbors.end());
    return tree;
}

Result run(const torch::Tensor& x, const Options& o) {
    const int64_t n = x.size(0), d = x.size(1), k = o.n_nodes;
#if defined(TENEX_WITH_CUDA)
    // (the box of the cells, the seed rows and their positions on the device, refused before any is made when the
    // device cannot hold them; the engine checks its own arrays)
    if (x.is_cuda())
        memory::require_blocks_room("the principal graph", {8 * d, 8 * d, 8 * k, 8 * k * d}, x.device().index(),
                                    " for the box of " + std::to_string(n) + " cells and " + std::to_string(k) +
                                        " seed rows");
#endif
    // Every squared distance below is taken between points of the box of the cells and of
    // the principal points. The box of the cells is checked here, before a distance is
    // computed, and the box with the principal points after each of their updates.
    const std::vector<int64_t> over_cells{0};
    const torch::Tensor low = x.amin(over_cells).to(torch::kCPU).contiguous();
    const torch::Tensor high = x.amax(over_cells).to(torch::kCPU).contiguous();
    const double* lo = low.data_ptr<double>();
    const double* hi = high.data_ptr<double>();
    const double box_limit = tnx_traj::largest_squared_diagonal(d);
    if (!tnx_traj::squared_length_in_range(squared_diagonal(lo, hi, nullptr, 0, d), box_limit))
        throw std::invalid_argument(tnx_traj::squared_length_message(
            "principal graph", "the squared diagonal of the bounding box of the embedding",
            box_limit, "Rescale the embedding."));
    const auto require_points_in_range = [&](const std::vector<double>& points) {
        if (!tnx_traj::all_values_finite(points.data(), k * d))
            throw std::runtime_error(tnx_traj::finite_range_message(
                "principal graph", "the principal points",
                "Rescale the embedding or check gamma and sigma."));
        if (!tnx_traj::squared_length_in_range(squared_diagonal(lo, hi, points.data(), k, d),
                                               box_limit))
            throw std::runtime_error(tnx_traj::squared_length_message(
                "principal graph",
                "the squared diagonal of the bounding box of the embedding and the principal points",
                box_limit, "Rescale the embedding or check gamma and sigma."));
    };
    std::unique_ptr<Engine> engine;
    if (x.is_cuda()) {
#if defined(TENEX_WITH_CUDA)
        engine = make_cuda_engine(x, k, o.sigma, o.tile_cells);
#else
        throw std::runtime_error("this build of the pseudotime extension has no CUDA support");
#endif
    } else {
        engine = make_cpu_engine(x, k, o.sigma, o.tile_cells);
    }

    // Lloyd iterations from the seed cells.
    const std::vector<int64_t> seeds = seed_cells(n, k);
    torch::Tensor seed_index = torch::from_blob(const_cast<int64_t*>(seeds.data()), {k},
                                                torch::kInt64).to(x.device());
    torch::Tensor seed_rows = x.index_select(0, seed_index).to(torch::kCPU).contiguous();
    std::vector<double> centers(seed_rows.data_ptr<double>(), seed_rows.data_ptr<double>() + k * d);
    std::vector<double> sums, updated;
    std::vector<int64_t> counts;
    for (int64_t iteration = 0; iteration < o.kmeans_iterations; ++iteration) {
        engine->kmeans_sums(centers, &sums, &counts);
        updated = centers;
        for (int64_t j = 0; j < k; ++j) {
            const int64_t count = counts[static_cast<size_t>(j)];
            if (count <= 0) continue;
            for (int64_t t = 0; t < d; ++t)
                updated[static_cast<size_t>(j * d + t)] =
                    sums[static_cast<size_t>(j * d + t)] / static_cast<double>(count);
        }
        double shift = 0.0;
        for (size_t e = 0; e < centers.size(); ++e) {
            const double difference = updated[e] - centers[e];
            shift = shift + difference * difference;
        }
        centers.swap(updated);
        require_points_in_range(centers);
        if (shift <= 1e-12) break;
    }

    // Principal graph iterations.
    Result result;
    double previous = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> s, b;
    for (int64_t iteration = 0; iteration < o.max_iterations; ++iteration) {
        const tnx_traj::mst::PointTree tree = spanning_tree(engine.get(), centers, k, d);
        require_spanning(tree, k);
        double tree_weight = 0.0;
        for (const tnx_traj::mst::Edge& edge : tree.edges) tree_weight = tree_weight + edge.weight;
        const double soft = -o.sigma * engine->soft_normalizers(centers);
        // Every soft weight of the first soft assignment rounds to 1 (sigma far above the squared distances: the
        // normalizer of every cell is the number of principal points), so the assignment carries no information and
        // the update puts every principal point at the mean of the cells, a graph defined by rounding only. Refused
        // as on the dense path.
        if (iteration == 0 && engine->every_normalizer_equals(static_cast<double>(k)))
            throw std::invalid_argument(
                "principal graph: sigma is so large that every cell is assigned equally to every principal point. "
                "Choose a smaller sigma (it is on the scale of the squared distances)");
        const double objective = tree_weight + o.gamma * soft;
        result.objectives.push_back(objective);
        result.iterations = iteration + 1;
        if (iteration > 0 &&
            std::abs(previous - objective) / std::max(std::abs(previous), 1e-12) < o.eps)
            break;
        previous = objective;
        engine->soft_sums(centers, &s, &b);
        centers = solve_tree(tree, s, b, o.gamma, k, d);
        require_points_in_range(centers);
    }

    // Final tree and projection of the cells onto its edges.
    result.tree = spanning_tree(engine.get(), centers, k, d);
    require_spanning(result.tree, k);
    const size_t e_count = result.tree.edges.size();
    std::vector<double> a(e_count * static_cast<size_t>(d)), ab(e_count * static_cast<size_t>(d));
    std::vector<double> len2(e_count);
    result.edge_lengths.resize(e_count);
    for (size_t e = 0; e < e_count; ++e) {
        const int64_t u = result.tree.edges[e].first, v = result.tree.edges[e].second;
        double sum = 0.0;
        for (int64_t t = 0; t < d; ++t) {
            a[e * static_cast<size_t>(d) + static_cast<size_t>(t)] = centers[static_cast<size_t>(u * d + t)];
            const double direction = centers[static_cast<size_t>(v * d + t)] -
                                     centers[static_cast<size_t>(u * d + t)];
            ab[e * static_cast<size_t>(d) + static_cast<size_t>(t)] = direction;
            sum = sum + direction * direction;
        }
        len2[e] = sum;
        result.edge_lengths[e] = std::sqrt(std::max(sum, 0.0));
    }
    engine->project(a, ab, len2, &result.best_edge, &result.best_fraction, &result.best_d2);
    result.centers = std::move(centers);
    return result;
}

tnx_traj::mst::PointTree points_tree(const torch::Tensor& points) {
    const int64_t k = points.size(0), d = points.size(1);
    const torch::Tensor host = points.to(torch::kCPU).contiguous();
    const std::vector<double> centers(host.data_ptr<double>(), host.data_ptr<double>() + k * d);
    std::unique_ptr<Engine> engine;
    if (points.is_cuda()) {
#if defined(TENEX_WITH_CUDA)
        engine = make_cuda_engine(points, k, 1.0, 0);
#else
        throw std::runtime_error("this build of the pseudotime extension has no CUDA support");
#endif
    } else {
        engine = make_cpu_engine(points, k, 1.0, 0);
    }
    return spanning_tree(engine.get(), centers, k, d);
}

void require_tree_points_in_range(const double* points, int64_t k, int64_t d) {
    // The box of the points starts as the first point.
    const double limit = tnx_traj::largest_squared_diagonal(d);
    if (k > 0 &&
        !tnx_traj::squared_length_in_range(squared_diagonal(points, points, points, k, d), limit))
        throw std::invalid_argument(tnx_traj::squared_length_message(
            "principal graph spanning tree",
            "the squared diagonal of the bounding box of the points", limit, "Rescale the points."));
}

}  // namespace tnx_pt::tiled_graph
